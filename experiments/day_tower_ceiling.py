"""How high can the day tower actually go? Ceiling, recency and extra label features.

The pooled metric is ~94% cross-day pairs, so reaching a pooled 0.80 needs a cross-day AUC of
about 0.82 -- i.e. near-perfect ordering of the eighteen test days' up-rates. This script
measures what the available day-level information can actually deliver:

A. **In-sample ceiling.** Fit the day model on a block and score the same block. This is
   optimistic by construction, but it bounds what the features could explain *if the
   relationship were perfectly known* -- if even this stays below 0.82, no estimator can reach
   0.80 out of sample.

B. **Recency.** Regimes persist, so a short trailing window may beat an expanding one. Fit on
   the last K days before each block for K in {25, 50, 100} versus expanding.

C. **Extra label-lag features.** Beyond the five breadth levels, the panel's lag flags encode
   streaks and transitions: share of stocks up two days running, share switching direction,
   share up all five days, mean up-count. These are calendar-free (lags are real sessions) and
   have not been screened yet.

Run: python -B experiments/day_tower_ceiling.py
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

from _daytower import (BLOCKS, DISPERSION, HOLDOUT, TRAIN_BLOCKS, block_stats,  # noqa: E402
                       dispersion_score, fixed_gate_score, gated_design, load_state,
                       pooled_auc)

RECENT = (25, 50, 100)
ALPHAS = (10.0, 30.0, 100.0, 300.0, 1000.0)


def label_features(day: pd.DataFrame) -> pd.DataFrame:
    """Day-level streak / transition statistics of the five realised lag sessions."""
    lags = day[[f"breadth_prev{k}" for k in range(5)]]
    out = pd.DataFrame(index=day.index)
    up = lags.to_numpy()
    out["streak_up2"] = up[:, 0] * up[:, 1]
    out["streak_dn2"] = (1 - up[:, 0]) * (1 - up[:, 1])
    out["switch_rate"] = np.abs(up[:, 0] - up[:, 1])
    out["all_up5"] = up.prod(axis=1)
    out["all_dn5"] = (1 - up).prod(axis=1)
    out["upcount_mean"] = up.mean(axis=1)
    out["upcount_sd"] = up.std(axis=1)
    out["streak3"] = up[:, 0] * up[:, 1] * up[:, 2]
    return out


def ridge_score(day: pd.DataFrame, fit_index: pd.Index, eval_index: pd.Index,
                alpha: float, features: str) -> pd.Series:
    if features == "gated":
        design = gated_design(day, fit_index)
    elif features == "simple":
        design = pd.DataFrame({"dispersion": dispersion_score(day, fit_index),
                               "breadth": pd.Series(
                                   sum(0.5 ** k * day[f"breadth_prev{k}"] for k in range(5)),
                                   index=day.index)})
        design["breadth"] = (design["breadth"] - design["breadth"].loc[fit_index].mean()) / (
            design["breadth"].loc[fit_index].std() or 1.0)
    else:
        raise ValueError(features)
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    model.fit(design.loc[fit_index], day.loc[fit_index, "target"])
    return pd.Series(model.predict(design.loc[eval_index]), index=eval_index)


def main() -> None:
    day = load_state().join(label_features(load_state()))
    print(f"days={len(day)}")

    # ---- C. screen the new label features -------------------------------------------------
    print("\n[C] extra label-lag features, trend-controlled association with next-day breadth:")
    screened = []
    for column in ("streak_up2", "streak_dn2", "switch_rate", "all_up5", "all_dn5",
                   "upcount_mean", "upcount_sd", "streak3"):
        stats = [block_stats(day, column, lo, hi) for _, lo, hi in TRAIN_BLOCKS]
        partials = np.array([s[0] for s in stats])
        trends = np.array([abs(s[1]) for s in stats])
        holdout = block_stats(day, column, *HOLDOUT[1:])
        if not np.isfinite(partials).all():
            continue
        passes = bool((partials.min() > 0 or partials.max() < 0) and trends.max() <= 0.30)
        screened.append({"feature": column, "partials": partials.round(3).tolist(),
                         "holdout": None if not np.isfinite(holdout[0]) else round(holdout[0], 4),
                         "passes_gate": passes})
        print(f"  {column:14s} {'PASS' if passes else 'no  '} "
              + " ".join(f"{v:+.2f}" for v in partials)
              + f"  trend<={trends.max():.2f}  E={holdout[0]:+.3f}")

    # ---- A. in-sample ceiling -------------------------------------------------------------
    print("\n[A] in-sample ceiling (fit and score the same block; optimistic upper bound):")
    ceilings = {}
    for name, lo, hi in BLOCKS:
        eval_index = day.index[(day.index >= lo) & (day.index <= hi)]
        best = None
        for alpha in ALPHAS:
            for features in ("simple", "gated"):
                score = ridge_score(day, eval_index, eval_index, alpha, features)
                auc = pooled_auc(day, score, eval_index.tolist())
                if best is None or auc > best["pooled_auc"]:
                    best = {"alpha": alpha, "features": features, "pooled_auc": round(auc, 5)}
        ceilings[name] = best
        print(f"  {name}: best in-sample pooled AUC = {best['pooled_auc']:.4f} "
              f"(alpha={best['alpha']:g}, {best['features']})")
    print("  -> an out-of-sample 0.80 requires the cross-day component near 0.82; compare above")

    # ---- B. recency -----------------------------------------------------------------------
    print("\n[B] recency: fit on the last K days before each block vs expanding:")
    rows = {}
    for name, lo, hi in BLOCKS:
        eval_index = day.index[(day.index >= lo) & (day.index <= hi)]
        for label, fit_index in [
                ("expanding", day.index[day.index <= lo - 2]),
                *[(f"recent{k}", day.index[(day.index >= max(0, lo - k)) & (day.index <= lo - 2)])
                  for k in RECENT]]:
            if len(fit_index) < 12:
                continue
            best = None
            for alpha in ALPHAS:
                for features in ("simple", "gated"):
                    score = ridge_score(day, fit_index, eval_index, alpha, features)
                    auc = pooled_auc(day, score, eval_index.tolist())
                    if best is None or auc > best[0]:
                        best = (auc, alpha, features)
            rows.setdefault(label, {})[name] = round(best[0], 5)
        rows.setdefault("fixed_gate", {})[name] = round(
            pooled_auc(day, fixed_gate_score(day, day.index[day.index <= lo - 2]).loc[eval_index],
                       eval_index.tolist()), 5)

    frame = pd.DataFrame(rows).T
    block_cols = [name for name, _, _ in TRAIN_BLOCKS]
    frame["roll_mean"] = frame[block_cols].mean(axis=1)
    frame["roll_worst"] = frame[block_cols].min(axis=1)
    print(frame.sort_values("roll_mean", ascending=False)
          .to_string(float_format=lambda v: f"{v:+.4f}"))

    out = ROOT / "experiments" / "day_tower_ceiling.json"
    out.write_text(json.dumps({"label_features": screened, "insample_ceiling": ceilings,
                               "recency": rows,
                               "metric_note": "pooled 0.80 needs cross-day AUC ~0.82 because "
                                              "cross-day pairs are 94.4% of the metric"},
                              indent=1), encoding="utf-8")
    print(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
