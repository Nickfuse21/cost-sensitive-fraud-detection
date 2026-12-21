"""Train on the first 60 % of time, calibrate on the next 20 %, report on the last 20 %.

python -m fraudguard train --out models/default --report docs/benchmark.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from fraudguard.data import build_features, load_transactions
from fraudguard.features import FEATURES
from fraudguard.model import Scorer, train
from fraudguard.policy import APPROVE, DECLINE, Costs, decide, outcome


def _ap(p: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(-p)
    ys = y[order]
    tp = np.cumsum(ys)
    return float((tp / np.arange(1, len(ys) + 1) * ys).sum() / ys.sum())


def run(out: Path, report: Path | None, cache: Path = Path(".cache"), costs: Costs | None = None) -> dict:
    costs = costs or Costs()
    t0 = time.perf_counter()
    d = load_transactions(cache)
    x = build_features(d, cache / "features.npy")
    y = d.label.values.astype(np.int8)
    split = d.split.values
    tr, va, te = (split == s for s in ("train", "val", "test"))

    booster, cal = train(x[tr], y[tr], x[va], y[va])
    raw_cols = [FEATURES.index(c) for c in ("amount", "category", "hour", "weekday")]
    base_booster, base_cal = _train_raw(x, y, tr, va, raw_cols)

    amount = d.amount.values
    day = ((d.ts - d.ts.min()).dt.total_seconds() // 86400).astype(int).values
    days_te = (d.ts[te].max() - d.ts[te].min()).total_seconds() / 86400
    p_va = cal(booster.predict(x[va]))
    p_te = cal(booster.predict(x[te]))
    p_base = base_cal(base_booster.predict(x[te][:, raw_cols]))

    # amount-blind decline threshold, the usual notebook answer, tuned on validation for cost
    grid = np.unique(np.quantile(p_va, np.linspace(0.9, 1, 400)))
    no_review = Costs(**{**costs.to_dict(), "review_capacity": 0})

    def thr_cost(t, p, mask):
        a = np.where(p >= t, DECLINE, APPROVE)
        days = (d.ts[mask].max() - d.ts[mask].min()).total_seconds() / 86400
        return outcome(a, y[mask], amount[mask], no_review, days)["total_cost"]

    best_t = float(min(grid, key=lambda t: thr_cost(t, p_va, va)))

    yt, at, dt = y[te], amount[te], day[te]
    scenarios = {
        "approve_everything": np.full(te.sum(), APPROVE),
        "decline_if_score_over_0.5": np.where(p_te >= 0.5, DECLINE, APPROVE),
        "best_single_threshold": np.where(p_te >= best_t, DECLINE, APPROVE),
        "expected_cost_no_review": decide(p_te, at, dt, no_review),
        "expected_cost_with_review": decide(p_te, at, dt, costs),
        "expected_cost_with_review_raw_features": decide(p_base, at, dt, costs),
    }
    results = {k: outcome(a, yt, at, costs, days_te) for k, a in scenarios.items()}
    worst = results["approve_everything"]["total_cost"]
    for r in results.values():
        r["saving_vs_no_model"] = round(worst - r["total_cost"], 2)

    rep = {
        "data": "Sparkov synthetic card transactions (CC0), 1.85M rows, time-ordered 60/20/20 split",
        "test_period_days": round(days_te, 1),
        "test_transactions": int(te.sum()),
        "test_frauds": int(yt.sum()),
        "ranking": {
            "behavioural_features_ap": round(_ap(p_te, yt), 4),
            "raw_fields_only_ap": round(_ap(p_base, yt), 4),
        },
        "calibration": _calibration_table(p_te, yt),
        "costs": costs.to_dict(),
        "best_single_threshold": round(best_t, 4),
        "policies": results,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    meta = {
        "features": FEATURES,
        "best_iteration": booster.best_iteration,
        "trained_on": "sparkov train split",
        "test": {k: results["expected_cost_with_review"][k] for k in ("total_cost", "fraud_amount_stopped_share")},
        "ap": rep["ranking"]["behavioural_features_ap"],
        "costs": costs.to_dict(),
    }
    Scorer(booster, cal, meta).save(out)
    _write_policy_explorer(out, p_te, yt, at, dt, days_te)
    if report:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(rep, indent=2))
    return rep


def _train_raw(x, y, tr, va, cols):
    import lightgbm as lgb

    from fraudguard.model import PARAMS, Calibration

    names = [FEATURES[c] for c in cols]
    dtr = lgb.Dataset(x[tr][:, cols], y[tr], feature_name=names, categorical_feature=["category"])
    dva = lgb.Dataset(x[va][:, cols], y[va], reference=dtr)
    b = lgb.train(PARAMS, dtr, 2000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    return b, Calibration.fit(b.predict(x[va][:, cols]), y[va])


def _calibration_table(p, y, bins=(0, 0.01, 0.05, 0.2, 0.5, 0.8, 1.0001)):
    rows = []
    for lo, hi in zip(bins, bins[1:], strict=False):
        m = (p >= lo) & (p < hi)
        if m.sum():
            rows.append({"range": [lo, min(hi, 1)], "n": int(m.sum()), "predicted": round(float(p[m].mean()), 4),
                         "actual": round(float(y[m].mean()), 4)})  # fmt: skip
    return rows


def _write_policy_explorer(out: Path, p, y, amount, day, days):
    """A compact sample of test scores for the console's cost sliders.

    Every fraud and every transaction scored above 0.001 is kept; the rest (low
    score, genuine) are thinned and carry a weight so totals stay right.
    """
    rng = np.random.default_rng(0)
    keep_all = (y == 1) | (p > 1e-3)
    rest = np.where(~keep_all)[0]
    rate = 0.02
    sampled = rest[rng.random(len(rest)) < rate]
    idx = np.sort(np.concatenate([np.where(keep_all)[0], sampled]))
    weight = np.where(keep_all[idx], 1.0, 1 / rate)
    data = {
        "days": round(days, 2),
        "p": np.round(p[idx], 5).tolist(),
        "y": y[idx].astype(int).tolist(),
        "amount": np.round(amount[idx], 2).tolist(),
        "day": (day[idx] - day.min()).astype(int).tolist(),
        "w": weight.tolist(),
    }
    (out / "explorer.json").write_text(json.dumps(data, separators=(",", ":")))
