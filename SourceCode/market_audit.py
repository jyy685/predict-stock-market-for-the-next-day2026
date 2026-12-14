"""Diagnostics after selection. No outputs from this module enter selection or calibration."""
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np
import pandas as pd

from market_evaluation import ORIGINS, block_metrics, paired_tests
from snapshot_features import CACHE


def large_pairs(days, before, after):
    """Track market direction mistakes separately from individual stock overlap."""
    rate = days.rate.to_numpy()
    count = days.n.to_numpy(dtype=float)
    gap = np.subtract.outer(rate, rate)
    mask = np.triu(np.abs(gap) >= .3, k=1)
    def direction(level):
        margin = np.subtract.outer(level, level)
        return np.where(np.abs(margin) <= 1e-10, 0, np.sign(margin * gap))
    old, new = direction(before), direction(after)
    fixed = mask & (old < 0) & (new > 0)
    missed = mask & (old > 0) & (new < 0)
    cost = missed * np.outer(count, count) * abs(gap)
    result = {"pairs": int(mask.sum()), "corrected": int(fixed.sum()), "new_errors": int(missed.sum())}
    result["tied_to_wrong"] = int((mask & (old == 0) & (new < 0)).sum())
    result["tied_to_right"] = int((mask & (old == 0) & (new > 0)).sum())
    result["tied_after"] = int((mask & (new == 0)).sum())
    if missed.any():
        i, j = np.unravel_index(cost.argmax(), cost.shape)
        result["largest_new_error"] = {"dates": [int(days.index[i]), int(days.index[j])],
                                      "rates": [rate[i], rate[j]]}
    return result


def stress_test(day, labels, oof):
    """Perturb the persistence threshold, keeping fitted forecasts and the decision fixed."""
    report, paired, sensitivity = {}, [], {}
    for origin, stop in [(100, 149), (150, 199), (200, 249), (250, 274)]:
        key = str(origin)
        y, scores = labels[key], oof[key]
        days = day.loc[origin:stop]
        dates = np.repeat(days.index, days.n.to_numpy(dtype=int)).to_numpy()
        persistence = days.persistence.to_numpy()
        index = dates - origin
        scales = {}
        for scale in (.025, .05, .10):
            multiplier = 1 - np.tanh(np.maximum(persistence, 0.) / scale)
            score = scores["base"] + multiplier[index] * (scores["full"] - scores["base"])
            if scale == .05:
                np.testing.assert_allclose(score, scores["guard_only"], atol=1e-12, rtol=0)
                guard_weight = multiplier.mean()
                score = scores["guard_only"]
            m, matrix, pairs, levels, _ = block_metrics(y, dates, score)
            scales[str(scale)] = {k: m[k] for k in ("pooled", "sparse6", "sparse9", "sparse12")}
            if scale == .05:
                wins, selected_levels = matrix, levels
        v4, baseline, _, v4_levels, _ = block_metrics(y, dates, scores["v4"])
        delta = wins - baseline
        d = np.ones(len(days)) - np.eye(len(days))
        loo = ((d @ delta) * d).sum(1) / ((d @ pairs) * d).sum(1)
        stats, draws = paired_tests({"base": baseline, "guard": wins}, pairs, origin + stop)
        report[key] = {
            "historical_persistence_mean": persistence.mean(),
            "realized_next_day_gap": (days.stay - days.bounce).mean(),
            "retained_correction_mean": guard_weight,
            "auc_delta_vs_v4": scales["0.05"]["pooled"] - v4["pooled"],
            "large_pairs_vs_v4": large_pairs(days, v4_levels, selected_levels),
            "vs_v4": stats["guard"],
            "loo_delta_vs_v4_max": loo.max(),
            "loo_delta_vs_v4_min_excluded_date": int(days.index[loo.argmin()]),
            "loo_delta_vs_v4_max_excluded_date": int(days.index[loo.argmax()]),
            "scales": scales,
        }
        if origin in ORIGINS:
            paired.append(draws["guard"])
            for scale, values in scales.items():
                sensitivity.setdefault(scale, []).append(values)
    report["rolling"] = {
        "delta_vs_v4_ci95": np.quantile(np.mean(paired, axis=0), [.025, .975]).tolist(),
        "scales": {k: pd.DataFrame(values).mean().to_dict() for k, values in sensitivity.items()},
    }
    return report


def archive_neural(path, seeds):
    """Archive the three controls trained through date 249 for reproducibility."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w") as archive:
        for mode in ("set", "warm", "cold"):
            for seed in seeds:
                name = f"{mode}_{seed}.pt"
                archive.writestr(ZipInfo(name), (CACHE / name).read_bytes(), compress_type=ZIP_DEFLATED)
