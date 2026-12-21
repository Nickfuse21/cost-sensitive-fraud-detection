"""The public benchmark: Sparkov synthetic card transactions (CC0).

1.85 million transactions from 999 cards, January 2019 to December 2020, with a
time-ordered 60/20/20 split. Downloaded from Hugging Face on first use
(tripathyShaswata/ledgerfm-demo-sparkov, a CC0 copy of the Kaggle
``kartik2112/fraud-detection`` data). No real people or cards.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

from fraudguard.features import FEATURES, FeatureStore, Txn

URL = "https://huggingface.co/datasets/tripathyShaswata/ledgerfm-demo-sparkov/resolve/main/sparkov.parquet"


def load_transactions(cache: Path = Path(".cache")):
    import pandas as pd

    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "sparkov.parquet"
    if not path.exists():
        urllib.request.urlretrieve(URL, path)
    d = pd.read_parquet(path, columns=["ts", "account", "counterparty", "amount", "category", "label", "split"])
    d = d.rename(columns={"account": "card", "counterparty": "merchant"})
    d["merchant"] = d["merchant"].str.removeprefix("fraud_")  # a quirk of the source, not a label
    return d.sort_values("ts", kind="stable").reset_index(drop=True)


def build_features(d, cache: Path | None = None) -> np.ndarray:
    """Replays every transaction in time order through one FeatureStore."""
    if cache and cache.exists():
        return np.load(cache)
    store = FeatureStore()
    out = np.empty((len(d), len(FEATURES)), dtype=np.float32)
    for i, (card, ts, amount, category, merchant) in enumerate(
        zip(d.card.values, d.ts, d.amount.values, d.category.values, d.merchant.values, strict=True)
    ):
        out[i] = store.score_and_update(Txn(card, ts.to_pydatetime(), float(amount), category, merchant))
    if cache:
        np.save(cache, out)
    return out
