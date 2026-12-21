"""Approve, review or decline by expected cost, not by a fixed score cut-off.

A $4 coffee at 40 % fraud risk and a $900 laptop at 5 % risk call for different
actions; one threshold on the score cannot see that. For every transaction the
policy compares what each action is expected to cost and takes the cheapest:

* approve: if it is fraud, you pay the amount plus the chargeback fee,
* decline: if it is genuine, you lose the sale's margin and annoy a customer,
* review: an analyst's time, plus a little friction for genuine customers;
  limited by how many reviews the team can do a day.

All costs are settings, because they differ by business.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

APPROVE, REVIEW, DECLINE = 0, 1, 2
ACTIONS = ["approve", "review", "decline"]


@dataclass
class Costs:
    chargeback_fee: float = 25.0  # per fraud let through, on top of the amount
    decline_fixed: float = 8.0  # per genuine customer declined: support call, churn risk
    decline_margin: float = 0.06  # share of the amount lost as margin when a genuine sale is declined
    review_cost: float = 4.0  # analyst time per review
    review_friction: float = 1.0  # cost to a genuine customer of a held transaction
    review_catch: float = 0.95  # share of reviewed frauds the analysts stop
    review_capacity: int = 200  # reviews per day; 0 = no review team

    def to_dict(self) -> dict:
        return asdict(self)


def expected_costs(p: np.ndarray, amount: np.ndarray, c: Costs) -> np.ndarray:
    """(n, 3) expected cost of approve, review, decline."""
    fraud_loss = amount + c.chargeback_fee
    approve = p * fraud_loss
    decline = (1 - p) * (c.decline_fixed + c.decline_margin * amount)
    review = c.review_cost + (1 - p) * c.review_friction + p * (1 - c.review_catch) * fraud_loss
    return np.stack([approve, review, decline], axis=1)


def decide(p: np.ndarray, amount: np.ndarray, day: np.ndarray, c: Costs) -> np.ndarray:
    """Cheapest action per transaction, with at most ``review_capacity`` reviews a day.

    When a day has more review candidates than capacity, the ones where review
    saves the most over the next-best action get the slots.
    """
    cost = expected_costs(p, amount, c)
    no_review = np.where(cost[:, APPROVE] <= cost[:, DECLINE], APPROVE, DECLINE)
    action = np.argmin(cost, axis=1)
    wants = np.where(action == REVIEW)[0]
    if c.review_capacity <= 0:
        return no_review
    if len(wants):
        gain = cost[wants, no_review[wants]] - cost[wants, REVIEW]
        order = np.lexsort((-gain, day[wants]))  # by day, biggest gain first
        ranked = wants[order]
        days = day[ranked]
        rank_in_day = np.arange(len(ranked)) - np.searchsorted(days, days, side="left")
        overflow = ranked[rank_in_day >= c.review_capacity]
        action[overflow] = no_review[overflow]
    return action


def outcome(action: np.ndarray, y: np.ndarray, amount: np.ndarray, c: Costs, days: float) -> dict:
    """Realised cost of a set of decisions, with the parts a fraud team reports."""
    fraud = y == 1
    approve, review, decline = (action == a for a in (APPROVE, REVIEW, DECLINE))
    rng = np.random.default_rng(0)
    caught_in_review = review & fraud & (rng.random(len(y)) < c.review_catch)
    missed = (approve & fraud) | (review & fraud & ~caught_in_review)
    fraud_loss = float((amount[missed] + c.chargeback_fee).sum())
    false_declines = decline & ~fraud
    decline_cost = float((c.decline_fixed + c.decline_margin * amount[false_declines]).sum())
    review_cost = float(review.sum() * c.review_cost + (review & ~fraud).sum() * c.review_friction)
    fraud_amount = float(amount[fraud].sum())
    stopped = float(amount[fraud & ~missed].sum())
    return {
        "total_cost": round(fraud_loss + decline_cost + review_cost, 2),
        "fraud_loss": round(fraud_loss, 2),
        "false_decline_cost": round(decline_cost, 2),
        "review_cost": round(review_cost, 2),
        "fraud_amount_stopped_share": round(stopped / fraud_amount, 4) if fraud_amount else None,
        "frauds_missed": int(missed.sum()),
        "frauds": int(fraud.sum()),
        "genuine_declined": int(false_declines.sum()),
        "genuine_declined_per_10k": round(float(false_declines.sum() / max((~fraud).sum(), 1) * 1e4), 2),
        "reviews_per_day": round(float(review.sum()) / days, 1),
        "declined": int(decline.sum()),
    }
