import sqlite3
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from fraudguard import api as api_mod
from fraudguard.features import FeatureStore, Txn
from fraudguard.rules import Conditions, Rule, backtest, first_match
from fraudguard.service import FraudService

NOON = datetime(2020, 6, 1, 12)


def txn(minutes=0, amount=25.0, card="tok_1111", merchant="Acme", category="grocery_pos"):
    return Txn(card, NOON + timedelta(minutes=minutes), amount, category, merchant)


def body(i, **kw):
    t = txn(**kw)
    return {"txn_id": f"t{i}", "card": t.card, "amount": t.amount, "category": t.category,
            "merchant": t.merchant, "ts": t.ts.isoformat()}  # fmt: skip


@pytest.fixture()
def client(model_dir, monkeypatch):
    monkeypatch.setattr(api_mod, "MODEL_DIR", model_dir)
    service = FraudService(model_dir)
    with TestClient(api_mod.create_app(service, warm=False)) as c:
        c.service = service
        yield c


# ---------- matching ----------


@pytest.mark.parametrize(
    ("when", "hit"),
    [
        (Conditions(cards=["tok_1111"]), True),
        (Conditions(cards=["tok_2222"]), False),
        (Conditions(merchants=[" ACME "]), True),
        (Conditions(categories=["travel"]), False),
        (Conditions(amount_over=25), False),
        (Conditions(amount_over=24.99, amount_under=25.01), True),
        (Conditions(risk_over=0.3), False),
        (Conditions(risk_under=0.3, merchants=["acme"]), True),
        (Conditions(risk_under=0.3, merchants=["other"]), False),  # every condition has to hold
    ],
)
def test_conditions(when, hit):
    assert when.match(txn(), 0.2, []) is hit


def test_velocity_counts_this_transaction_and_only_the_window():
    now = txn().ts.timestamp()
    recent = [(now - 3 * 3600, 500.0, "travel"), (now - 1800, 40.0, "travel"), (now - 60, 40.0, "travel")]
    assert Conditions(window="1h", count_over=2).match(txn(), 0, recent)
    assert not Conditions(window="1h", count_over=3).match(txn(), 0, recent)
    assert Conditions(window="24h", count_over=3).match(txn(), 0, recent)
    assert Conditions(window="1h", spend_over=104).match(txn(), 0, recent)
    assert not Conditions(window="1h", spend_over=105).match(txn(), 0, recent)


def test_approve_beats_decline_beats_review_and_dead_rules_are_skipped():
    any_amount = Conditions(amount_over=0)
    past = datetime.now(timezone.utc) - timedelta(seconds=1)
    review, decline, approve = (Rule(i, a, a, any_amount) for i, a in enumerate(["review", "decline", "approve"], 1))
    assert first_match([review, decline, approve], txn(), 0, []) is approve
    approve.enabled = False
    assert first_match([review, decline, approve], txn(), 0, []) is decline
    decline.expires_at = past
    assert first_match([review, decline, approve], txn(), 0, []) is review


def test_backtest_counts_outcomes_and_changed_decisions():
    log = [
        (txn(0, 10), 0.0, "approve", 0),
        (txn(5, 10), 0.0, "approve", 0),
        (txn(10, 10), 0.9, "decline", 1),
        (txn(11, 10, card="other"), 0.0, "approve", 0),
        (txn(20, 10), 0.1, "approve", None),
    ]
    r = backtest("decline", Conditions(window="1h", count_over=2), log)
    assert r == {
        "checked": 5, "matched": 2, "changed": 1, "amount": 20.0, "fraud": 1, "genuine": 0, "unknown": 1
    }  # fmt: skip


# ---------- through the API ----------


def test_block_a_card_from_a_past_decision(client):
    client.post("/v1/score", json=body(1))
    r = client.post("/v1/rules", json={"name": "Reported stolen", "action": "decline", "card_of": "t1"})
    assert r.status_code == 201, r.text
    assert r.json()["when"] == {"cards": ["…1111"]}  # the token itself never leaves
    d = client.post("/v1/score", json=body(2, minutes=600)).json()
    assert d["action"] == "decline" and d["model_action"] == "approve"
    assert d["rule"] == {"id": r.json()["id"], "name": "Reported stolen"}
    assert client.post("/v1/score", json=body(3, card="tok_9999")).json()["rule"] is None
    again = client.post("/v1/score", json=body(2, minutes=600)).json()
    assert again["replayed"] and again["rule"] == d["rule"]
    client.post("/v1/feedback", json={"txn_id": "t2", "fraud": True})
    listed = client.get("/v1/rules").json()[0]
    assert (listed["decided"], listed["fraud"], listed["genuine"]) == (1, 1, 0)


def test_switch_off_and_delete(client):
    rid = client.post("/v1/rules", json={"name": "r", "action": "decline", "when": {"merchants": ["Acme"]}}).json()[
        "id"
    ]
    assert client.post("/v1/score", json=body(1)).json()["action"] == "decline"
    client.patch(f"/v1/rules/{rid}", json={"enabled": False})
    assert client.post("/v1/score", json=body(2)).json()["rule"] is None
    client.patch(f"/v1/rules/{rid}", json={"enabled": True})
    assert client.post("/v1/score", json=body(3)).json()["action"] == "decline"
    assert client.delete(f"/v1/rules/{rid}").status_code == 200
    assert client.post("/v1/score", json=body(4)).json()["rule"] is None
    assert client.get("/v1/decisions").json()[-1]["rule"]["name"] == "r"  # the log keeps the name
    assert client.delete(f"/v1/rules/{rid}").status_code == 404
    assert client.patch(f"/v1/rules/{rid}", json={"enabled": True}).status_code == 404


def test_testing_a_rule_changes_nothing(client):
    for i in range(5):
        client.post("/v1/score", json=body(i, minutes=i))
    client.post("/v1/feedback", json={"txn_id": "t4", "fraud": True})
    r = client.post("/v1/rules/test", json={"action": "decline", "when": {"window": "1h", "count_over": 3}}).json()
    assert (r["checked"], r["matched"], r["fraud"], r["unknown"]) == (5, 2, 1, 1)
    assert client.get("/v1/rules").json() == []


@pytest.mark.parametrize(
    "bad",
    [
        {"when": {}},
        {"when": {"count_over": 3}},
        {"when": {"window": "1h"}},
        {"when": {"window": "2h", "count_over": 3}},
        {"when": {"amount_over": 50, "amount_under": 20}},
        {"when": {"categories": ["casino"]}},
        {"when": {"amount_ovr": 50, "merchants": ["Acme"]}},
        {"when": {"amount_over": 5}, "action": "ban"},
        {"when": {"amount_over": 5}, "expires_at": "2020-01-01T00:00:00"},
    ],
)
def test_bad_rules_are_refused(client, bad):
    assert client.post("/v1/rules", json={"name": "r", "action": "decline", **bad}).status_code == 422
    assert client.get("/v1/rules").json() == []


def test_unknown_transaction_and_key(client, monkeypatch):
    r = {"name": "r", "action": "decline", "card_of": "nope"}
    assert client.post("/v1/rules", json=r).status_code == 404
    monkeypatch.setattr(api_mod, "API_KEY", "secret")
    assert client.get("/v1/rules").status_code == 401
    assert client.post("/v1/rules", json=r).status_code == 401


# ---------- restart ----------


def test_restart_keeps_history_rules_and_review_slots(model_dir, tmp_path):
    db = tmp_path / "d.sqlite"
    one = FraudService(model_dir, db)
    one.add_rule("look", "review", Conditions(amount_over=100))
    one.costs.review_capacity = 5
    for i in range(6):
        one.score(f"t{i}", txn(i * 10, 90 + 5 * i))
    two = FraudService(model_dir, db)
    nxt = txn(61, 80)
    assert two.store.features(nxt) == one.store.features(nxt)
    assert two._reviews == one._reviews and two._reviews["2020-06-01"] == 3
    assert [r.name for r in two.rules] == ["look"]


def test_warm_puts_older_history_before_the_log(model_dir):
    old = [txn(-60 * 24 * 10 + i, 30) for i in range(5)]
    live = [txn(i, 50) for i in range(3)]
    s = FraudService(model_dir)
    for i, t in enumerate(live):
        s.score(f"t{i}", t)
    assert s.warm(iter(old)) == 5
    want = FeatureStore()
    for t in old + live:
        want.update(t)
    assert s.store.features(txn(5)) == want.features(txn(5))


def test_decision_log_from_2_0_still_opens(model_dir, tmp_path):
    db = tmp_path / "old.sqlite"
    con = sqlite3.connect(db)
    con.execute(
        "create table decisions (txn_id text primary key, card text not null, ts text not null, amount real not null, "
        "category text not null, merchant text not null, p real not null, action text not null, expected json not null, "
        "reasons json not null, decided_at real not null, label integer)"
    )
    con.execute(
        "insert into decisions values ('a', 'tok_1', '2020-06-01T10:00:00', 5, 'travel', 'm', 0.1, 'approve', '{}', '[]', 1, null)"
    )
    con.commit()
    con.close()
    s = FraudService(model_dir, db)
    old = s.recent()[0]
    assert old["rule"] is None and old["model_action"] == "approve"
    assert s.score("b", txn())["action"]
