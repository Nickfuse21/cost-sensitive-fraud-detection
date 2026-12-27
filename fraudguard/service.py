"""Live scoring: feature store, model, policy and a decision log."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from fraudguard.features import CATEGORIES, FeatureStore, Txn
from fraudguard.model import Scorer
from fraudguard.policy import ACTIONS, Costs, decide, expected_costs
from fraudguard.rules import Conditions, Rule, backtest, first_match

SCHEMA = """
create table if not exists decisions (
  txn_id text primary key,
  card text not null,
  ts text not null,
  amount real not null,
  category text not null,
  merchant text not null,
  p real not null,
  action text not null,
  expected json not null,
  reasons json not null,
  decided_at real not null,
  label integer,
  rule_id integer,
  rule_name text,
  model_action text
);
create index if not exists decisions_ts on decisions(decided_at);
create table if not exists rules (
  id integer primary key autoincrement,
  name text not null,
  action text not null,
  conditions json not null,
  enabled integer not null default 1,
  expires_at text,
  created_at text not null
);
"""
ADDED_COLUMNS = {"rule_id": "integer", "rule_name": "text", "model_action": "text"}  # since 2.1


def _txn(r: sqlite3.Row) -> Txn:
    return Txn(r["card"], datetime.fromisoformat(r["ts"]), r["amount"], r["category"], r["merchant"])


class FraudService:
    def __init__(self, model_dir: Path, db_path: Path | str = ":memory:", costs: Costs | None = None) -> None:
        self.scorer = Scorer.load(model_dir)
        self.costs = costs or Costs(**self.scorer.meta.get("costs", {}))
        self.store = FeatureStore()
        self.lock = threading.Lock()
        self.db = sqlite3.connect(str(db_path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        have = {r["name"] for r in self.db.execute("pragma table_info(decisions)")}
        for name, kind in ADDED_COLUMNS.items():
            if name not in have:
                self.db.execute(f"alter table decisions add column {name} {kind}")
        self.db.commit()
        self.model_dir = model_dir
        self.rules = self._load_rules()
        # Reviews already used per day, and every card's history, survive a restart.
        self._reviews = Counter(
            {
                r["day"]: r["n"]
                for r in self.db.execute(
                    "select substr(ts, 1, 10) day, count(*) n from decisions where action = 'review' group by day"
                )
            }
        )
        self._replay_log(self.store, 0)

    # ---------- history ----------
    def warm(self, transactions) -> int:
        """Rebuilds the feature store from older history plus the decision log.

        ``transactions`` must be in time order and must not include anything already
        in the log. Scoring goes on with the current store until the new one is ready.
        """
        store = FeatureStore()
        n = 0
        for t in transactions:
            store.update(t)
            n += 1
        last = self._replay_log(store, 0)
        with self.lock:
            self._replay_log(store, last)  # decisions made while the lines above ran
            self.store = store
        return n

    def _replay_log(self, store: FeatureStore, after: int) -> int:
        """Adds logged transactions after row ``after``, in the order they arrived."""
        for r in self.db.execute("select rowid, * from decisions where rowid > ? order by rowid", (after,)):
            store.update(_txn(r))
            after = r["rowid"]
        return after

    # ---------- scoring ----------
    def score(self, txn_id: str, t: Txn, explain: bool = True) -> dict:
        if t.category not in CATEGORIES:
            raise ValueError(f"unknown category {t.category!r}; expected one of {', '.join(CATEGORIES)}")
        with self.lock:
            row = self.db.execute("select * from decisions where txn_id = ?", (txn_id,)).fetchone()
            if row:  # retried request: same answer, history not counted twice
                return {**self._row(row), "replayed": True}
            x = np.array([self.store.features(t)], dtype=np.float32)
            p = float(self.scorer.probability(x)[0])
            day = t.ts.strftime("%Y-%m-%d")
            used = self._reviews[day]
            capped = Costs(**{**self.costs.to_dict(), "review_capacity": max(self.costs.review_capacity - used, 0)})
            model_action = ACTIONS[int(decide(np.array([p]), np.array([t.amount]), np.array([0]), capped)[0])]
            card = self.store.cards.get(t.card)
            rule = first_match(self.rules, t, p, card.recent if card else ())
            action = rule.action if rule else model_action
            if action == "review":
                self._reviews[day] += 1
            cost = expected_costs(np.array([p]), np.array([t.amount]), self.costs)[0]
            expected = {a: round(float(c), 2) for a, c in zip(ACTIONS, cost, strict=True)}
            reasons = self.scorer.reasons(x)[0] if explain and action != "approve" else []
            self.store.update(t)
            self.db.execute(
                "insert into decisions (txn_id, card, ts, amount, category, merchant, p, action, expected, reasons, "
                "decided_at, rule_id, rule_name, model_action) values (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (txn_id, t.card, t.ts.isoformat(), t.amount, t.category, t.merchant, p, action,
                 json.dumps(expected), json.dumps(reasons), time.time(),
                 rule.id if rule else None, rule.name if rule else None, model_action),
            )  # fmt: skip
            self.db.commit()
        return {
            "txn_id": txn_id,
            "p": round(p, 5),
            "action": action,
            "model_action": model_action,
            "rule": {"id": rule.id, "name": rule.name} if rule else None,
            "expected_cost": expected,
            "reasons": reasons,
        }

    def _row(self, r: sqlite3.Row) -> dict:
        return {
            "txn_id": r["txn_id"],
            "p": round(r["p"], 5),
            "action": r["action"],
            "model_action": r["model_action"] or r["action"],
            "rule": {"id": r["rule_id"], "name": r["rule_name"]} if r["rule_id"] else None,
            "expected_cost": json.loads(r["expected"]),
            "reasons": json.loads(r["reasons"]),
        }

    # ---------- feedback ----------
    def feedback(self, txn_id: str, fraud: bool) -> bool:
        with self.lock:
            cur = self.db.execute("update decisions set label = ? where txn_id = ?", (int(fraud), txn_id))
            self.db.commit()
            return cur.rowcount == 1

    # ---------- rules ----------
    def _load_rules(self) -> list[Rule]:
        return [
            Rule(
                r["id"],
                r["name"],
                r["action"],
                Conditions(**json.loads(r["conditions"])),
                bool(r["enabled"]),
                datetime.fromisoformat(r["expires_at"]) if r["expires_at"] else None,
            )
            for r in self.db.execute("select * from rules order by id")
        ]

    def add_rule(self, name: str, action: str, when: Conditions, expires_at: datetime | None = None) -> int:
        with self.lock:
            cur = self.db.execute(
                "insert into rules (name, action, conditions, expires_at, created_at) values (?,?,?,?,?)",
                (
                    name,
                    action,
                    json.dumps(asdict(when)),
                    expires_at.isoformat() if expires_at else None,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            self.db.commit()
            self.rules = self._load_rules()
            return cur.lastrowid

    def enable_rule(self, rule_id: int, enabled: bool) -> bool:
        return self._change_rule("update rules set enabled = ? where id = ?", (int(enabled), rule_id))

    def delete_rule(self, rule_id: int) -> bool:
        return self._change_rule("delete from rules where id = ?", (rule_id,))

    def _change_rule(self, sql: str, args: tuple) -> bool:
        with self.lock:
            changed = self.db.execute(sql, args).rowcount == 1
            self.db.commit()
            self.rules = self._load_rules()
            return changed

    def list_rules(self) -> list[dict]:
        """Rules, newest first, with what each has decided so far. Card tokens are masked."""
        used = {
            r["rule_id"]: r
            for r in self.db.execute(
                "select rule_id, count(*) n, sum(label = 1) fraud, sum(label = 0) genuine "
                "from decisions where rule_id is not null group by rule_id"
            )
        }
        out = []
        for rule in reversed(self.rules):
            when = {k: v for k, v in asdict(rule.when).items() if v not in (None, [])}
            if "cards" in when:
                when["cards"] = ["…" + c[-4:] for c in when["cards"]]
            hits = used.get(rule.id)
            out.append(
                {
                    "id": rule.id,
                    "name": rule.name,
                    "action": rule.action,
                    "when": when,
                    "enabled": rule.enabled,
                    "expires_at": rule.expires_at.isoformat() if rule.expires_at else None,
                    "live": rule.live(),
                    "decided": hits["n"] if hits else 0,
                    "fraud": (hits["fraud"] or 0) if hits else 0,
                    "genuine": (hits["genuine"] or 0) if hits else 0,
                }
            )
        return out

    def test_rule(self, action: str, when: Conditions, limit: int = 50_000) -> dict:
        """Runs a rule over the latest logged decisions without changing anything."""
        rows = self.db.execute(
            "select * from (select rowid as n, * from decisions order by rowid desc limit ?) order by n", (limit,)
        )
        return backtest(action, when, ((_txn(r), r["p"], r["action"], r["label"]) for r in rows))

    def card_of(self, txn_id: str) -> str | None:
        row = self.db.execute("select card from decisions where txn_id = ?", (txn_id,)).fetchone()
        return row["card"] if row else None

    # ---------- reporting ----------
    def recent(self, limit: int = 50, actions: tuple[str, ...] = ACTIONS) -> list[dict]:
        q = f"select * from decisions where action in ({','.join('?' * len(actions))}) order by decided_at desc limit ?"
        rows = self.db.execute(q, (*actions, limit)).fetchall()
        return [
            {**self._row(r), "card": "…" + r["card"][-4:], "amount": r["amount"], "category": r["category"],
             "merchant": r["merchant"], "ts": r["ts"], "label": r["label"]}
            for r in rows
        ]  # fmt: skip

    def stats(self) -> dict:
        rows = self.db.execute(
            "select action, count(*) n, sum(amount) amount, sum(label = 1) fraud, sum(label is not null) labelled "
            "from decisions group by action"
        ).fetchall()
        by = {r["action"]: dict(r) for r in rows}
        total = sum(r["n"] for r in rows)
        return {
            "transactions": total,
            "by_action": {
                a: {k: by.get(a, {}).get(k) or 0 for k in ("n", "amount", "fraud", "labelled")} for a in ACTIONS
            },
            "cards_tracked": len(self.store.cards),
            "costs": self.costs.to_dict(),
            "model": self.scorer.meta,
            "at": datetime.now(timezone.utc).isoformat(),
        }

    def set_costs(self, costs: Costs) -> None:
        with self.lock:
            self.costs = costs
