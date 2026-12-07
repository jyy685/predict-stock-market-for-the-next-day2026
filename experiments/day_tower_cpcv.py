"""Experiment 3: combinatorial purged CV, to see whether the rolling-fold gains are real.

Three fixed folds give three numbers and no sense of spread. López de Prado's purged
combinatorial CV (Advances in Financial Machine Learning, ch. 7) instead evaluates every
combination of held-out blocks, with an embargo around each held-out block so no training label
overlaps the test window. With a one-day label horizon purging has nothing to remove, so the
embargo is what matters -- the same rule the shipped pipeline already uses as ``fit <= first-2``.

Each split concatenates several non-contiguous held-out blocks, which mimics the real test
block: a handful of days sampled out of a long calendar. Reported per variant: mean, spread,
worst case, and the fraction of splits above 0.5. Paired differences answer "is the gate worth
anything over plain dispersion?".

Run: python -B experiments/day_tower_cpcv.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _daytower import (dispersion_score, fixed_gate_score, load_state,  # noqa: E402
                       pooled_auc, purged_combinations)

N_BLOCKS = 10
K_TEST = 2
EMBARGO = 1
GATE_SCALES = (0.03, 0.05, 0.10)
WEIGHTS_BREADTH = (0.15, 0.25, 0.35)


def variants(day: pd.DataFrame, fit_index: pd.Index, eval_index: pd.Index,
             seed: int) -> dict[str, pd.Series]:
    out = {"dispersion_only": dispersion_score(day, fit_index)}
    for scale in GATE_SCALES:
        for weight in WEIGHTS_BREADTH:
            out[f"gate_s{scale:g}_w{weight:g}"] = fixed_gate_score(
                day, fit_index, weight_breadth=weight, scale=scale)
    # Fresh draw per split so the control is unbiased (a single shared draw is not).
    rng = np.random.default_rng(seed)
    out["random_control"] = pd.Series(rng.normal(size=len(day)), index=day.index)
    return {name: score.loc[eval_index] for name, score in out.items()}


def main() -> None:
    day = load_state()
    train_days = day.index[day.index <= 249].to_numpy()
    splits = list(purged_combinations(train_days, N_BLOCKS, K_TEST, EMBARGO))
    print(f"days={len(train_days)}  blocks={N_BLOCKS}  held-out per split={K_TEST}  "
          f"splits={len(splits)}  embargo={EMBARGO}")

    records: dict[str, list[float]] = {}
    for split_id, (train_set, test_set) in enumerate(splits):
        fit_index = pd.Index(train_set)
        eval_index = pd.Index(test_set)
        scores = variants(day, fit_index, eval_index, 20261207 + split_id)
        for name, score in scores.items():
            records.setdefault(name, []).append(pooled_auc(day, score, list(test_set)))

    frame = pd.DataFrame({
        name: {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)),
               "min": float(np.min(values)), "max": float(np.max(values)),
               "share_above_0.5": float(np.mean(np.array(values) > 0.5)),
               "n_splits": len(values)}
        for name, values in records.items()}).T
    frame = frame.sort_values("mean", ascending=False)
    print("\nCombinatorial purged CV over train blocks 0-249 (random control should sit at 0.5):")
    print(frame.to_string(float_format=lambda v: f"{v:.4f}"))

    base = np.array(records["dispersion_only"])
    print("\nPaired difference against dispersion_only (same splits):")
    for name in frame.index:
        if name == "dispersion_only":
            continue
        delta = np.array(records[name]) - base
        wins = int((delta > 0).sum())
        print(f"  {name:20s} mean {delta.mean():+.4f}  sd {delta.std(ddof=1):.4f}  "
              f"better in {wins}/{len(delta)} splits")

    best = frame.index[0]
    reference = records[best]
    print(f"\nBest variant: {best}  mean={np.mean(reference):.4f} "
          f"95% interval [{np.quantile(reference, 0.025):.4f}, {np.quantile(reference, 0.975):.4f}]")

    out = ROOT / "experiments" / "day_tower_cpcv.json"
    out.write_text(json.dumps({
        "protocol": {"n_blocks": N_BLOCKS, "k_test": K_TEST, "embargo": EMBARGO,
                     "splits": len(splits), "label_horizon": 1,
                     "note": "purge is a no-op at a one-day horizon; the embargo does the work"},
        "per_split": {k: [round(v, 6) for v in vals] for k, vals in records.items()},
        "summary": frame.to_dict(orient="index")}, indent=1), encoding="utf-8")
    print(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
