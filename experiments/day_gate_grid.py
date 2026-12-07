"""Grid the gate's two hyper-parameters on all four blocks.

The gate is ``1 * dispersion + w_b * tanh(ac_smooth10 / scale) * breadth``. ``scale`` sets how
quickly the breadth weight saturates as measured persistence rises, ``w_b`` how much breadth can
contribute at all. Both were hand-set; this script reports the whole grid on the three rolling
folds and the official validation block so the choice is documented rather than assumed.

Run: python -B experiments/day_gate_grid.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _daytower import (BLOCKS, HOLDOUT, TRAIN_BLOCKS, fixed_gate_score,  # noqa: E402
                       load_state, pooled_auc)

SCALES = (0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20)
WEIGHTS = (0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
BASELINE = {"rolling_mean_pooled": 0.54350, "rolling_worst_pooled": 0.52643,
            "val_pooled": 0.54973}


def main() -> None:
    day = load_state()
    rows = {}
    for scale in SCALES:
        for weight in WEIGHTS:
            per_block = {}
            for name, lo, hi in BLOCKS:
                fit_index = day.index[day.index <= lo - 2]
                eval_index = day.index[(day.index >= lo) & (day.index <= hi)]
                score = fixed_gate_score(day, fit_index, weight_breadth=weight, scale=scale)
                per_block[name] = round(pooled_auc(day, score.loc[eval_index], eval_index.tolist()), 5)
            rolling = [per_block[n] for n, _, _ in TRAIN_BLOCKS]
            rows[f"s{scale:g}_w{weight:g}"] = {
                **per_block,
                "roll_mean": round(float(np.mean(rolling)), 5),
                "roll_worst": round(float(np.min(rolling)), 5),
                "min_all": round(float(min(rolling + [per_block["E"]])), 5),
                "gates_passed": bool(np.mean(rolling) > BASELINE["rolling_mean_pooled"]
                                     and np.min(rolling) > BASELINE["rolling_worst_pooled"]
                                     and per_block["E"] > BASELINE["val_pooled"])}

    frame = pd.DataFrame(rows).T
    frame = frame.sort_values("roll_mean", ascending=False)
    cols = [f"{lo}-{hi}" for lo, hi in ((b[1], b[2]) for b in TRAIN_BLOCKS)]
    print(f"reference baseline: roll {BASELINE['rolling_mean_pooled']} / "
          f"worst {BASELINE['rolling_worst_pooled']} / val {BASELINE['val_pooled']}")
    print("\nTop 12 by rolling mean:")
    print(frame.head(12).to_string(float_format=lambda v: f"{v:+.4f}"))
    passing = frame[frame["gates_passed"].astype(bool)]
    print(f"\nconfigurations passing all three pooled gates: {len(passing)}")
    if len(passing):
        print(passing.head(10).to_string(float_format=lambda v: f"{v:+.4f}"))
    best_robust = frame.sort_values("min_all", ascending=False).head(5)
    print("\nTop 5 by worst block across all four:")
    print(best_robust.to_string(float_format=lambda v: f"{v:+.4f}"))

    shipped = frame.loc["s0.05_w0.25"]
    print(f"\ncurrently shipped (s0.05_w0.25): roll {shipped['roll_mean']:.4f}, "
          f"worst {shipped['roll_worst']:.4f}, val {shipped['E']:.4f}")

    out = ROOT / "experiments" / "day_gate_grid.json"
    out.write_text(json.dumps({"grid": rows, "baseline": BASELINE,
                               "scales": list(SCALES), "weights": list(WEIGHTS)},
                              indent=1), encoding="utf-8")
    print(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
