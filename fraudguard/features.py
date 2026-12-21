"""Behavioural features computed one transaction at a time.

The same ``FeatureStore`` builds the training set (replaying history in time
order) and serves the live API, so the model sees in production exactly what it
saw in training. Each transaction's features use only earlier transactions of
that card; the store is updated after the features are taken.

Labels are never used here. Chargebacks arrive weeks late, so a feature built
from them would not exist at decision time.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime

CATEGORIES = [
    "entertainment", "food_dining", "gas_transport", "grocery_net", "grocery_pos", "health_fitness", "home",
    "kids_pets", "misc_net", "misc_pos", "personal_care", "shopping_net", "shopping_pos", "travel",
]  # fmt: skip
CAT_INDEX = {c: i for i, c in enumerate(CATEGORIES)}
WINDOWS = {"1h": 3600, "24h": 86400, "7d": 7 * 86400}

FEATURES = [
    "amount", "log_amount", "category", "hour", "night", "weekday",
    "card_history", "secs_since_last", "amount_z_card", "amount_ratio_card_max",
    "new_merchant", "category_share", "hour_share",
    "n_1h", "n_24h", "n_7d", "amt_1h", "amt_24h", "amt_7d",
    "n_24h_same_category", "amount_z_category",
]  # fmt: skip


@dataclass
class Txn:
    card: str
    ts: datetime
    amount: float
    category: str
    merchant: str


class Welford:
    __slots__ = ("n", "mean", "m2", "max")

    def __init__(self) -> None:
        self.n, self.mean, self.m2, self.max = 0, 0.0, 0.0, 0.0

    def add(self, x: float) -> None:
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)
        self.max = max(self.max, x)

    @property
    def std(self) -> float:
        return math.sqrt(self.m2 / (self.n - 1)) if self.n > 1 else 0.0

    def z(self, x: float) -> float:
        if self.n < 3:
            return 0.0
        return (x - self.mean) / max(self.std, 1.0)


@dataclass
class CardState:
    recent: deque = field(default_factory=deque)  # (epoch seconds, amount, category) within 7 days
    amounts: Welford = field(default_factory=Welford)
    merchants: set = field(default_factory=set)
    categories: dict = field(default_factory=lambda: defaultdict(int))
    hours: list = field(default_factory=lambda: [0] * 6)  # 4-hour buckets
    last: float | None = None


class FeatureStore:
    def __init__(self) -> None:
        self.cards: dict[str, CardState] = {}
        self.category_amounts: dict[str, Welford] = defaultdict(Welford)

    def features(self, t: Txn) -> list[float]:
        """Features for ``t`` from history only; does not change the store."""
        s = self.cards.get(t.card) or CardState()
        now = t.ts.timestamp()
        n = s.amounts.n
        counts = dict.fromkeys(WINDOWS, 0)
        sums = dict.fromkeys(WINDOWS, 0.0)
        same_cat_24h = 0
        for ts, amt, cat in s.recent:
            age = now - ts
            for w, span in WINDOWS.items():
                if age <= span:
                    counts[w] += 1
                    sums[w] += amt
            if age <= 86400 and cat == t.category:
                same_cat_24h += 1
        hour = t.ts.hour
        return [
            t.amount,
            math.log1p(t.amount),
            CAT_INDEX.get(t.category, -1),
            hour,
            float(hour < 5),
            t.ts.weekday(),
            n,
            math.log1p(now - s.last) if s.last is not None else -1.0,
            s.amounts.z(t.amount),
            t.amount / s.amounts.max if s.amounts.max else -1.0,
            float(t.merchant not in s.merchants) if n else -1.0,
            s.categories.get(t.category, 0) / n if n else -1.0,
            s.hours[hour // 4] / n if n else -1.0,
            counts["1h"],
            counts["24h"],
            counts["7d"],
            sums["1h"],
            sums["24h"],
            sums["7d"],
            same_cat_24h,
            self.category_amounts[t.category].z(t.amount),
        ]

    def update(self, t: Txn) -> None:
        s = self.cards.setdefault(t.card, CardState())
        now = t.ts.timestamp()
        s.recent.append((now, t.amount, t.category))
        while s.recent and now - s.recent[0][0] > WINDOWS["7d"]:
            s.recent.popleft()
        s.amounts.add(t.amount)
        s.merchants.add(t.merchant)
        s.categories[t.category] += 1
        s.hours[t.ts.hour // 4] += 1
        s.last = now
        self.category_amounts[t.category].add(t.amount)

    def score_and_update(self, t: Txn) -> list[float]:
        f = self.features(t)
        self.update(t)
        return f
