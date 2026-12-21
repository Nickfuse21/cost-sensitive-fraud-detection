"""Gradient-boosted scorer with calibrated probabilities and reason codes."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fraudguard.features import CATEGORIES, FEATURES

PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
}

REASONS = {
    "amount": "Large amount",
    "log_amount": "Large amount",
    "category": "Risky merchant category",
    "hour": "Unusual time of day",
    "night": "Late-night transaction",
    "weekday": "Day of week",
    "card_history": "Little history on this card",
    "secs_since_last": "Time since the card's last transaction",
    "amount_z_card": "Far above this card's usual amount",
    "amount_ratio_card_max": "Above anything this card has spent",
    "new_merchant": "First time at this merchant",
    "category_share": "Category this card rarely uses",
    "hour_share": "Hour this card rarely uses",
    "n_1h": "Many transactions in the last hour",
    "n_24h": "Many transactions in the last day",
    "n_7d": "Many transactions this week",
    "amt_1h": "High spend in the last hour",
    "amt_24h": "High spend in the last day",
    "amt_7d": "High spend this week",
    "n_24h_same_category": "Repeated purchases in one category today",
    "amount_z_category": "Far above the usual amount for this category",
}


NEEDS_HISTORY = {"secs_since_last", "amount_ratio_card_max", "new_merchant", "category_share", "hour_share"}


@dataclass
class Calibration:
    """Isotonic map from raw score to probability, fitted on the validation period."""

    x: list[float]
    y: list[float]

    def __call__(self, raw: np.ndarray) -> np.ndarray:
        return np.interp(raw, self.x, self.y)

    @classmethod
    def fit(cls, raw: np.ndarray, label: np.ndarray, bins: int = 200) -> Calibration:
        from sklearn.isotonic import IsotonicRegression

        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw, label)
        grid = np.unique(np.quantile(raw, np.linspace(0, 1, bins)))
        grid = np.unique(np.concatenate([grid, np.linspace(raw.min(), raw.max(), 50)]))
        return cls(grid.tolist(), iso.predict(grid).tolist())


class Scorer:
    def __init__(self, booster, calibration: Calibration, meta: dict) -> None:
        self.booster = booster
        self.calibration = calibration
        self.meta = meta

    def probability(self, x: np.ndarray) -> np.ndarray:
        return self.calibration(self.booster.predict(x))

    def reasons(self, x: np.ndarray, top: int = 3) -> list[list[dict]]:
        """Features pushing each score up the most (TreeSHAP contributions)."""
        contrib = self.booster.predict(x, pred_contrib=True)[:, :-1]
        out = []
        for row, c in zip(x, contrib, strict=True):
            seen, items = set(), []
            for j in np.argsort(-c):
                if c[j] <= 0 or len(items) == top:
                    break
                text = REASONS[FEATURES[j]]
                if FEATURES[j] in NEEDS_HISTORY and row[j] == -1:
                    text = "New card, no history yet"
                if text in seen:
                    continue
                seen.add(text)
                value = (
                    CATEGORIES[int(row[j])] if FEATURES[j] == "category" and row[j] >= 0 else round(float(row[j]), 3)
                )
                items.append({"feature": FEATURES[j], "reason": text, "value": value, "weight": round(float(c[j]), 3)})
            out.append(items)
        return out

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(folder / "model.txt"))
        (folder / "calibration.json").write_text(json.dumps({"x": self.calibration.x, "y": self.calibration.y}))
        (folder / "meta.json").write_text(json.dumps(self.meta, indent=2))

    @classmethod
    def load(cls, folder: Path) -> Scorer:
        import lightgbm as lgb

        booster = lgb.Booster(model_file=str(folder / "model.txt"))
        cal = Calibration(**json.loads((folder / "calibration.json").read_text()))
        return cls(booster, cal, json.loads((folder / "meta.json").read_text()))


def train(x_tr, y_tr, x_va, y_va, rounds: int = 2000, threads: int = 0):
    import lightgbm as lgb

    params = {**PARAMS, "num_threads": threads}
    dtr = lgb.Dataset(x_tr, y_tr, feature_name=FEATURES, categorical_feature=["category"], free_raw_data=False)
    dva = lgb.Dataset(x_va, y_va, reference=dtr)
    booster = lgb.train(params, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    raw_va = booster.predict(x_va, num_iteration=booster.best_iteration)
    booster.free_dataset()
    return booster, Calibration.fit(raw_va, y_va)
