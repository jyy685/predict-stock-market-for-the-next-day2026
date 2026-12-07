"""Scan every day-level feature for a stable relationship with next-day market breadth.

A day feature is only usable for the pooled metric if its association with the day's up-rate
keeps the same sign across independent time blocks. This script reports, per feature, the
rank correlation with logit(next-day up-rate) inside each block:
  block A = dates 0-99 (context only), B = 100-149, C = 150-199, D = 200-249, E = validation 250-274.
Reporting all blocks side by side exposes features that only work in one regime.

Run: python -B experiments/day_feature_scan.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import logit
from scipy.stats import spearmanr

from day_tower import NET_COLS, add_history, build_day_table, load_split

ROOT = Path(__file__).resolve().parent.parent
BLOCKS = {"B_100_149": (100, 149), "C_150_199": (150, 199),
          "D_200_249": (200, 249), "E_val_250_274": (250, 274)}
MIN_ABS_MEAN = 0.08


def main() -> None:
    net = pq.read_table(ROOT / "Features" / "network_features.parquet", columns=NET_COLS).to_pandas()
    train = load_split("Train", net)
    val = load_split("Validation", net)
    del net
    day = add_history(pd.concat([build_day_table(train, True), build_day_table(val, True)]))
    # Target: the day's own up-rate in logit space, i.e. what a water-level model must order.
    day["target"] = logit((day["rate"].clip(1e-6, 1 - 1e-6)))
    day = day.loc[day.index >= 60]
    excluded = {"rate", "n", "sum", "target"}
    features = [c for c in day.columns if c not in excluded]

    rows = {}
    for feature in features:
        series = day[feature]
        if series.notna().sum() < 100 or series.nunique() < 5:
            continue
        corrs, counts = {}, {}
        for name, (lo, hi) in BLOCKS.items():
            mask = (day.index >= lo) & (day.index <= hi)
            x = series[mask].to_numpy(dtype=float)
            y = day.loc[mask, "target"].to_numpy(dtype=float)
            ok = np.isfinite(x) & np.isfinite(y)
            counts[name] = int(ok.sum())
            corrs[name] = float(spearmanr(x[ok], y[ok]).statistic) if ok.sum() > 20 else np.nan
        values = np.array([corrs[k] for k in BLOCKS], dtype=float)
        if not np.isfinite(values).all():
            continue
        rows[feature] = {
            "corr": {k: round(v, 4) for k, v in corrs.items()},
            "mean": round(float(values.mean()), 4),
            "min": round(float(values.min()), 4),
            "max": round(float(values.max()), 4),
            "sign_consistent": bool(values.min() > 0 or values.max() < 0),
        }

    frame = pd.DataFrame(rows).T
    frame["mean"] = frame["mean"].astype(float)
    frame["abs_mean"] = frame["mean"].abs()
    stable = frame[(frame["sign_consistent"]) & (frame["abs_mean"] >= MIN_ABS_MEAN)]
    stable = stable.sort_values("abs_mean", ascending=False)
    print(f"{len(frame)} features scanned; {int(frame['sign_consistent'].sum())} sign-consistent; "
          f"{len(stable)} stable and |mean rho| >= {MIN_ABS_MEAN}")
    print("\nStable features (rho per block):")
    for name, row in stable.iterrows():
        c = row["corr"]
        print(f"  {name:28s} B={c['B_100_149']:+.3f} C={c['C_150_199']:+.3f} "
              f"D={c['D_200_249']:+.3f} E={c['E_val_250_274']:+.3f} mean={row['mean']:+.3f}")

    print("\nTop 20 by |mean rho| regardless of consistency:")
    for name, row in frame.sort_values("abs_mean", ascending=False).head(20).iterrows():
        c = row["corr"]
        flag = "ok " if row["sign_consistent"] else "MIX"
        print(f"  {flag} {name:26s} B={c['B_100_149']:+.3f} C={c['C_150_199']:+.3f} "
              f"D={c['D_200_249']:+.3f} E={c['E_val_250_274']:+.3f} mean={row['mean']:+.3f}")

    out = ROOT / "experiments" / "day_feature_scan.json"
    out.write_text(json.dumps({"blocks": list(BLOCKS), "features": rows}, indent=1), encoding="utf-8")
    print(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
