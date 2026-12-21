"""Live scoring: feature store, model, policy and a decision log."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from fraudguard.features import CATEGORIES, FeatureStore, Txn
from fraudguard.model import Scorer
from fraudguard.policy import ACTIONS, Costs, decide, expected_costs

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
  label integer
);
create index if not exists decisions_ts on decisions(decided_at);
"""


class FraudService:
    def __init__(self, model_dir: Path, db_path: Path | str = ":memory:", costs: Costs | None = None) -> None:
        self.scorer = Scorer.load(model_dir)
        self.costs = costs or Costs(**self.scorer.meta.get("costs", {}))
        self.store = FeatureStore()
        self.lock = threading.Lock()
        self.db = sqlite3.connect(str(db_path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.model_dir = model_dir
        self._reviews_today: dict[str, int] = {}

    # ---------- warm start ----------
    def warm(self, transactions) -> int:
        """Replays history into the feature store without scoring or logging it."""
        n = 0
        with self.lock:
            for t in transactions:
                self.store.update(t)
                n += 1
        return n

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
            used = self._reviews_today.get(day, 0)
            capped = Costs(**{**self.costs.to_dict(), "review_capacity": max(self.costs.review_capacity - used, 0)})
            action = ACTIONS[int(decide(np.array([p]), np.array([t.amount]), np.array([0]), capped)[0])]
            if action == "review":
                self._reviews_today = {day: used + 1}
            cost = expected_costs(np.array([p]), np.array([t.amount]), self.costs)[0]
            expected = {a: round(float(c), 2) for a, c in zip(ACTIONS, cost, strict=True)}
            reasons = self.scorer.reasons(x)[0] if explain and action != "approve" else []
            self.store.update(t)
            self.db.execute(
                "insert into decisions values (?,?,?,?,?,?,?,?,?,?,?,null)",
                (txn_id, t.card, t.ts.isoformat(), t.amount, t.category, t.merchant, p, action,
                 json.dumps(expected), json.dumps(reasons), time.time()),
            )  # fmt: skip
            self.db.commit()
        return {"txn_id": txn_id, "p": round(p, 5), "action": action, "expected_cost": expected, "reasons": reasons}

    def _row(self, r: sqlite3.Row) -> dict:
        return {
            "txn_id": r["txn_id"],
            "p": round(r["p"], 5),
            "action": r["action"],
            "expected_cost": json.loads(r["expected"]),
            "reasons": json.loads(r["reasons"]),
        }

    # ---------- feedback ----------
    def feedback(self, txn_id: str, fraud: bool) -> bool:
        with self.lock:
            cur = self.db.execute("update decisions set label = ? where txn_id = ?", (int(fraud), txn_id))
            self.db.commit()
            return cur.rowcount == 1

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
