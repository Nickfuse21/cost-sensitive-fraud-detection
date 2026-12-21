import numpy as np

from fraudguard.policy import APPROVE, DECLINE, REVIEW, Costs, decide, expected_costs, outcome


def test_amount_changes_the_decision_at_the_same_risk():
    c = Costs(review_capacity=0)
    p = np.array([0.1, 0.1])
    amount = np.array([5.0, 900.0])
    a = decide(p, amount, np.zeros(2, int), c)
    assert a[0] == APPROVE and a[1] == DECLINE


def test_middle_risk_goes_to_review():
    c = Costs()
    a = decide(np.array([0.3]), np.array([300.0]), np.zeros(1, int), c)
    assert a[0] == REVIEW
    cost = expected_costs(np.array([0.3]), np.array([300.0]), c)[0]
    assert cost[REVIEW] < min(cost[APPROVE], cost[DECLINE])


def test_review_capacity_is_per_day_and_keeps_the_most_valuable():
    c = Costs(review_capacity=2)
    p = np.full(6, 0.3)
    amount = np.array([100, 800, 400, 100, 800, 400.0])
    day = np.array([0, 0, 0, 1, 1, 1])
    a = decide(p, amount, day, c)
    for d in (0, 1):
        idx = np.where(day == d)[0]
        assert (a[idx] == REVIEW).sum() == 2
        assert a[idx][np.argmin(amount[idx])] != REVIEW  # the smallest stake loses its slot


def test_no_review_team_means_approve_or_decline():
    a = decide(np.array([0.3, 0.01]), np.array([300.0, 20.0]), np.zeros(2, int), Costs(review_capacity=0))
    assert set(a) <= {APPROVE, DECLINE}


def test_outcome_accounts_for_every_cost():
    c = Costs(
        chargeback_fee=10, decline_fixed=5, decline_margin=0.1, review_cost=2, review_friction=1, review_catch=1.0
    )
    action = np.array([APPROVE, DECLINE, DECLINE, REVIEW, REVIEW])
    y = np.array([1, 1, 0, 1, 0])
    amount = np.array([100.0, 50.0, 200.0, 30.0, 40.0])
    r = outcome(action, y, amount, c, days=1)
    assert r["fraud_loss"] == 110  # the approved fraud plus fee; reviewed fraud caught
    assert r["false_decline_cost"] == 25  # 5 + 10% of 200
    assert r["review_cost"] == 2 * 2 + 1
    assert r["total_cost"] == 140
    assert r["frauds_missed"] == 1 and r["genuine_declined"] == 1
