"""Honest re-test of the recency idea: hyper-parameters chosen out of sample.

The first pass of ``day_tower_ceiling.py`` picked the best alpha and feature set *per block using
that block's own AUC*, so its recency numbers were optimistic. This version fixes the honest
protocol instead: choose the configuration on blocks B+C, then read it off on D (the most recent
train block) and E (validation), which are the two blocks closest in time to the test period.

Run: python -B experiments/day_tower_recency.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _daytower import (BLOCKS, dispersion_score, fixed_gate_score, gated_design,  # noqa: E402
                       load_state, pooled_auc, rank_normal)

WINDOWS = (0, 50, 75, 100, 150)  # 0 = expanding
ALPHAS = (30.0, 100.0, 300.0, 1000.0)
FEATURES = ("simple", "gated")


def design(day: pd.DataFrame, fit_index: pd.Index, features: str) -> pd.DataFrame:
    if features == "gated":
        return gated_design(day, fit_index)
    breadth = rank_normal(sum(0.5 ** k * day[f"breadth_prev{k}"] for k in range(5)), fit_index)
    return pd.DataFrame({"dispersion": dispersion_score(day, fit_index), "breadth": breadth})


def fit_index_for(day: pd.DataFrame, lo: int, window: int) -> pd.Index:
    pool = day.index[day.index <= lo - 2]
    if window == 0:
        return pool
    return pool[pool >= lo - 2 - window]


def score_block(day: pd.DataFrame, lo: int, hi: int, window: int, alpha: float,
                features: str) -> float:
    fit_index = fit_index_for(day, lo, window)
    eval_index = day.index[(day.index >= lo) & (day.index <= hi)]
    if len(fit_index) < 15:
        return np.nan
    frame = design(day, fit_index, features)
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    model.fit(frame.loc[fit_index], day.loc[fit_index, "target"])
    return pooled_auc(day, pd.Series(model.predict(frame.loc[eval_index]), index=eval_index),
                      eval_index.tolist())


def main() -> None:
    day = load_state()
    grid = {}
    for window in WINDOWS:
        for features in FEATURES:
            for alpha in ALPHAS:
                key = f"w{window}_{features}_a{alpha:g}"
                grid[key] = {name: round(score_block(day, lo, hi, window, alpha, features), 5)
                             for name, lo, hi in BLOCKS}
                grid[key]["select_score"] = round(np.mean([grid[key]["B"], grid[key]["C"]]), 5)

    frame = pd.DataFrame(grid).T
    reference = {}
    for name, lo, hi in BLOCKS:
        eval_index = day.index[(day.index >= lo) & (day.index <= hi)]
        reference[name] = round(pooled_auc(day, fixed_gate_score(day, day.index[day.index <= lo - 2])
                                           .loc[eval_index], eval_index.tolist()), 5)
    frame.loc["shipped_fixed_gate"] = {**reference,
                                       "select_score": round(np.mean([reference["B"],
                                                                      reference["C"]]), 5)}

    chosen = frame.drop(index="shipped_fixed_gate").sort_values("select_score", ascending=False)
    print("Configurations ranked on B+C only (so D and E are untouched):")
    print(chosen.head(10).to_string(float_format=lambda v: f"{v:+.4f}"))

    best_key = chosen.index[0]
    best = frame.loc[best_key]
    print(f"\nchosen on B+C: {best_key}")
    print(f"  B={best['B']:.4f} C={best['C']:.4f} | D={best['D']:.4f} E={best['E']:.4f}")
    print(f"  shipped fixed gate: D={reference['D']:.4f} E={reference['E']:.4f}")
    print(f"  recent-block mean (D,E): chosen {np.mean([best['D'], best['E']]):.4f} vs "
          f"shipped {np.mean([reference['D'], reference['E']]):.4f}")

    print("\nFull grid for the recency windows (fixed alpha=100):")
    subset = frame[frame.index.str.contains("_a100$")]
    print(subset.to_string(float_format=lambda v: f"{v:+.4f}"))

    out = ROOT / "experiments" / "day_tower_recency.json"
    out.write_text(json.dumps({"protocol": "configurations selected on B+C; D and E untouched",
                               "grid": grid, "shipped_reference": reference,
                               "chosen": best_key}, indent=1), encoding="utf-8")
    print(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
