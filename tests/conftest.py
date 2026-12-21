from datetime import datetime, timedelta

import numpy as np
import pytest

from fraudguard.features import CATEGORIES, FEATURES, FeatureStore, Txn
from fraudguard.model import Scorer, train


def stream(n_cards=40, days=30, seed=0):
    """Small synthetic history: normal spending, plus bursts of large online purchases (fraud)."""
    rng = np.random.default_rng(seed)
    start = datetime(2020, 1, 1)
    rows = []
    for c in range(n_cards):
        card = f"card{c:04d}"
        t = start + timedelta(hours=float(rng.uniform(0, 24)))
        while t < start + timedelta(days=days):
            rows.append(
                (t, Txn(card, t, float(rng.gamma(2, 25)), str(rng.choice(CATEGORIES[:6])), f"m{rng.integers(8)}"), 0)
            )
            t += timedelta(hours=float(rng.exponential(10)))
        if c % 4 == 0:  # card gets compromised
            t = start + timedelta(days=float(rng.uniform(10, days - 2)))
            for _ in range(4):
                rows.append(
                    (t, Txn(card, t, float(rng.uniform(300, 1200)), "shopping_net", f"x{rng.integers(100)}"), 1)
                )
                t += timedelta(minutes=float(rng.uniform(5, 40)))
    rows.sort(key=lambda r: r[0])
    return [(txn, label) for _, txn, label in rows]


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    data = stream()
    store = FeatureStore()
    x = np.array([store.score_and_update(t) for t, _ in data], dtype=np.float32)
    y = np.array([lab for _, lab in data])
    cut = int(len(x) * 0.7)
    booster, cal = train(x[:cut], y[:cut], x[cut:], y[cut:], rounds=200, threads=1)
    out = tmp_path_factory.mktemp("model")
    Scorer(booster, cal, {"features": FEATURES}).save(out)
    (out / "explorer.json").write_text('{"days": 1, "p": [], "y": [], "amount": [], "day": [], "w": []}')
    return out
