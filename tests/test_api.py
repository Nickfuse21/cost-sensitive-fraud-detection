from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from fraudguard import api as api_mod
from fraudguard.service import FraudService


@pytest.fixture()
def client(model_dir, monkeypatch):
    monkeypatch.setattr(api_mod, "MODEL_DIR", model_dir)
    service = FraudService(model_dir)
    with TestClient(api_mod.create_app(service, warm=False)) as c:
        c.service = service
        yield c


def body(i, amount=25.0, minutes=0, category="grocery_pos", card="card-1", merchant="m1"):
    ts = datetime(2020, 6, 1, 12) + timedelta(minutes=minutes)
    return {
        "txn_id": f"t{i}",
        "card": card,
        "amount": amount,
        "category": category,
        "merchant": merchant,
        "ts": ts.isoformat(),
    }


def test_score_returns_a_decision_with_costs(client):
    r = client.post("/v1/score", json=body(1))
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["action"] in {"approve", "review", "decline"}
    assert set(d["expected_cost"]) == {"approve", "review", "decline"}
    assert 0 <= d["p"] <= 1


def test_retried_request_is_not_counted_twice(client):
    first = client.post("/v1/score", json=body(7)).json()
    again = client.post("/v1/score", json=body(7)).json()
    assert again["replayed"] and again["action"] == first["action"]
    assert client.service.store.cards["card-1"].amounts.n == 1


def test_burst_of_large_online_purchases_is_flagged(client):
    for i in range(30):
        client.post("/v1/score", json=body(i, amount=20 + i % 5, minutes=i * 600, merchant=f"m{i % 4}"))
    actions = [
        client.post(
            "/v1/score",
            json=body(100 + k, amount=950, minutes=30 * 600 + k * 10, category="shopping_net", merchant=f"x{k}"),
        ).json()
        for k in range(3)
    ]
    assert any(a["action"] != "approve" for a in actions)
    flagged = next(a for a in actions if a["action"] != "approve")
    assert flagged["reasons"] and all("reason" in r for r in flagged["reasons"])


def test_feedback_and_stats(client):
    client.post("/v1/score", json=body(1))
    assert client.post("/v1/feedback", json={"txn_id": "t1", "fraud": True}).status_code == 200
    assert client.post("/v1/feedback", json={"txn_id": "nope", "fraud": True}).status_code == 404
    s = client.get("/v1/stats").json()
    assert s["transactions"] == 1
    assert sum(v["fraud"] for v in s["by_action"].values()) == 1
    assert client.get("/v1/decisions").json()[0]["label"] == 1


def test_validation(client):
    assert client.post("/v1/score", json={**body(1), "category": "casino"}).status_code == 422
    assert client.post("/v1/score", json={**body(1), "amount": -5}).status_code == 422
    bad = {**client.get("/v1/policy").json(), "decline_margin": 3}
    assert client.put("/v1/policy", json=bad).status_code == 422


def test_policy_change_applies(client):
    costs = client.get("/v1/policy").json()
    r = client.put("/v1/policy", json={**costs, "review_capacity": 0})
    assert r.status_code == 200 and client.get("/v1/policy").json()["review_capacity"] == 0


def test_api_key(client, monkeypatch):
    monkeypatch.setattr(api_mod, "API_KEY", "secret")
    assert client.post("/v1/score", json=body(1)).status_code == 401
    assert client.post("/v1/score", json=body(1), headers={"X-API-Key": "secret"}).status_code == 200
