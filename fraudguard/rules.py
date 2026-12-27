"""Rules a fraud team writes by hand, applied on top of the model.

A model learns from labels that arrive weeks late. When a card is reported stolen
or a merchant is under attack, someone has to be able to say so now. A rule is an
action plus conditions; every condition that is set has to hold.

When several rules match, approve wins over decline, and decline over review.
Approve rules override everything else, including the model, so keep them narrow.
Within one action the oldest rule is named as the reason.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from fraudguard.features import WINDOWS, Txn

PRECEDENCE = {"approve": 0, "decline": 1, "review": 2}


@dataclass
class Conditions:
    cards: list[str] = field(default_factory=list)
    merchants: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    amount_over: float | None = None
    amount_under: float | None = None
    risk_over: float | None = None
    risk_under: float | None = None
    window: str | None = None  # a key of features.WINDOWS, for the two limits below
    count_over: int | None = None  # transactions on the card in the window, this one included
    spend_over: float | None = None  # spend on the card in the window, this one included

    def __post_init__(self) -> None:
        # sets, because a blocklist can hold thousands of entries and is checked on every payment
        self._cards = set(self.cards)
        self._merchants = {m.strip().lower() for m in self.merchants}

    def problem(self) -> str | None:
        """What is wrong with these conditions, or None."""
        velocity = self.count_over is not None or self.spend_over is not None
        if velocity and self.window is None:
            return "count_over and spend_over need a window"
        if self.window is not None and not velocity:
            return "window needs count_over or spend_over"
        for low, high in ((self.amount_over, self.amount_under), (self.risk_over, self.risk_under)):
            if low is not None and high is not None and low >= high:
                return "the lower limit has to be below the upper limit"
        if not any(v not in (None, []) for v in asdict(self).values()):
            return "a rule needs at least one condition"
        return None

    def match(self, t: Txn, p: float, recent: Iterable[tuple]) -> bool:
        """``recent`` holds the card's earlier transactions as (epoch seconds, amount, ...)."""
        if self.cards and t.card not in self._cards:
            return False
        if self.merchants and t.merchant.strip().lower() not in self._merchants:
            return False
        if self.categories and t.category not in self.categories:
            return False
        if self.amount_over is not None and not t.amount > self.amount_over:
            return False
        if self.amount_under is not None and not t.amount < self.amount_under:
            return False
        if self.risk_over is not None and not p > self.risk_over:
            return False
        if self.risk_under is not None and not p < self.risk_under:
            return False
        if self.window is not None:
            now, span = t.ts.timestamp(), WINDOWS[self.window]
            amounts = [r[1] for r in recent if now - r[0] <= span]
            if self.count_over is not None and not len(amounts) + 1 > self.count_over:
                return False
            if self.spend_over is not None and not sum(amounts) + t.amount > self.spend_over:
                return False
        return True


@dataclass
class Rule:
    id: int
    name: str
    action: str
    when: Conditions
    enabled: bool = True
    expires_at: datetime | None = None

    def live(self, now: datetime | None = None) -> bool:
        return self.enabled and (self.expires_at is None or self.expires_at > (now or datetime.now(timezone.utc)))


def first_match(rules: list[Rule], t: Txn, p: float, recent: Iterable[tuple]) -> Rule | None:
    now = datetime.now(timezone.utc)
    for rule in sorted(rules, key=lambda r: (PRECEDENCE[r.action], r.id)):
        if rule.live(now) and rule.when.match(t, p, recent):
            return rule
    return None


def backtest(action: str, when: Conditions, log: Iterable[tuple[Txn, float, str, int | None]]) -> dict:
    """What a rule would have done to past decisions: (transaction, risk, action taken, label or None)."""
    recent: dict[str, deque] = defaultdict(deque)
    out = {"checked": 0, "matched": 0, "changed": 0, "amount": 0.0, "fraud": 0, "genuine": 0, "unknown": 0}
    longest = max(WINDOWS.values())
    for t, p, taken, label in log:
        out["checked"] += 1
        history = recent[t.card]
        if when.match(t, p, history):
            out["matched"] += 1
            out["changed"] += taken != action
            out["amount"] += t.amount
            out["unknown" if label is None else "fraud" if label else "genuine"] += 1
        now = t.ts.timestamp()
        history.append((now, t.amount))
        while now - history[0][0] > longest:
            history.popleft()
    out["amount"] = round(out["amount"], 2)
    return out
