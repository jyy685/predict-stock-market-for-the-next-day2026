"""Experiment 1+2: learned market-guided gate (MASTER-style) and DDG-DA-style reweighting.

The shipped day tower multiplies breadth by ``tanh(ac_smooth10 / 0.05)``: a hand-picked
functional form over a single regime scalar. MASTER (AAAI 2024) instead lets market
information *gate* the model, so this experiment replaces the hand-picked form with a ridge
regression on breadth x market-state interactions, and adds a DDG-DA (AAAI 2022) variant that
reweights training days by how closely their state resembles the evaluation block.

All variants are scored identically: fit on days <= first-2, rank-normalise and standardise on
those days only, then report pooled AUC on each of the four blocks.

Run: python -B experiments/day_gate_learned.py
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

from _daytower import (BLOCKS, DISPERSION, HOLDOUT, STATE, TRAIN_BLOCKS,  # noqa: E402
                       breadth_score, dispersion_score, fixed_gate_score, gated_design,
                       load_state, pooled_auc, similarity_weights)

ALPHAS = (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)


def block_index(day: pd.DataFrame, lo: int, hi: int) -> pd.Index:
    return day.index[(day.index >= lo) & (day.index <= hi)]


def learned_score(day: pd.DataFrame, fit_index: pd.Index, eval_index: pd.Index,
                  alpha: float, weights: pd.Series | None = None) -> pd.Series:
    design = gated_design(day, fit_index)
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    fit_kwargs = {}
    if weights is not None:
        fit_kwargs["ridge__sample_weight"] = weights.to_numpy()
    model.fit(design.loc[fit_index], day.loc[fit_index, "target"], **fit_kwargs)
    return pd.Series(model.predict(design.loc[eval_index]), index=eval_index), model


def main() -> None:
    day = load_state()
    print(f"days={len(day)}  blocks={[b[0] for b in BLOCKS]}")
    print("state vector:", ", ".join(STATE))

    rows = {}
    coefficients = {}
    for lo, hi in ((b[1], b[2]) for b in BLOCKS):
        period = "official" if (lo, hi) == HOLDOUT[1:] else f"{lo}-{hi}"
        fit_index = day.index[day.index <= lo - 2]
        eval_index = block_index(day, lo, hi)

        fixed = fixed_gate_score(day, fit_index).loc[eval_index]
        rows.setdefault("dispersion_only", {})[period] = round(
            pooled_auc(day, dispersion_score(day, fit_index).loc[eval_index], eval_index.tolist()), 5)
        rows.setdefault("fixed_gate", {})[period] = round(
            pooled_auc(day, fixed, eval_index.tolist()), 5)

        for alpha in ALPHAS:
            score, model = learned_score(day, fit_index, eval_index, alpha)
            key = f"learned_a{alpha:g}"
            rows.setdefault(key, {})[period] = round(pooled_auc(day, score, eval_index.tolist()), 5)
            if period == "official":
                coefficients.setdefault("learned_a%g" % alpha, dict(
                    zip(gated_design(day, fit_index).columns,
                        np.round(model[-1].coef_, 4).tolist())))

            weights = similarity_weights(day, fit_index, eval_index)
            score_w, model_w = learned_score(day, fit_index, eval_index, alpha, weights)
            key_w = f"learned_sim_a{alpha:g}"
            rows.setdefault(key_w, {})[period] = round(pooled_auc(day, score_w, eval_index.tolist()), 5)
            if period == "official":
                coefficients.setdefault("learned_sim_a%g" % alpha, dict(
                    zip(gated_design(day, fit_index).columns,
                        np.round(model_w[-1].coef_, 4).tolist())))

    frame = pd.DataFrame(rows).T
    block_cols = [f"{lo}-{hi}" for lo, hi in ((b[1], b[2]) for b in TRAIN_BLOCKS)]
    frame["roll_mean"] = frame[block_cols].mean(axis=1)
    frame["roll_worst"] = frame[block_cols].min(axis=1)
    frame["min_all"] = frame[[*block_cols, "official"]].min(axis=1)
    frame = frame.sort_values("roll_mean", ascending=False)
    print("\nPooled AUC by block (baseline reference: roll 0.5435 / val 0.5497):")
    print(frame.to_string(float_format=lambda v: f"{v:+.4f}"))

    best = frame.index[0]
    print(f"\nBest rolling mean: {best}  (roll {frame.loc[best, 'roll_mean']:.4f}, "
          f"worst {frame.loc[best, 'roll_worst']:.4f}, val {frame.loc[best, 'official']:.4f})")
    fixed_row = frame.loc["fixed_gate"]
    print(f"Shipped fixed gate:      roll {fixed_row['roll_mean']:.4f}, "
          f"worst {fixed_row['roll_worst']:.4f}, val {fixed_row['official']:.4f}")

    if coefficients:
        sample = next(iter(coefficients))
        print(f"\nCoefficients fitted on days<=248 ({sample}):")
        for name, value in coefficients[sample].items():
            print(f"  {name:24s} {value:+.4f}")

    out = ROOT / "experiments" / "day_gate_learned.json"
    out.write_text(json.dumps({"variants": rows, "coefficients": coefficients,
                               "state_vector": list(STATE),
                               "dispersion": list(DISPERSION),
                               "alphas": list(ALPHAS)}, indent=1), encoding="utf-8")
    print(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
