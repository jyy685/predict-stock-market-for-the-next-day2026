"""V164: blend the V122 day ordering with the new cross-sectional shape composite.

V122 (public 0.65173) is the strongest recorded submission.  The PCA/shape scan found a
small family of cross-sectional shape statistics in financial-statement fields
(feature080_iqr, feature106_meanabs, feature186_kurt) whose equal-weight composite scores
0.5621 on the three rolling folds -- about the level of V122 (0.5654) and nearly
uncorrelated with it on the test day ordering (-0.229).  This script adds that composite to
V122's day-level logit score and keeps V122's within-day ordering unchanged.

Inputs:
  * the V122 submission, ``Results/V122/Submission_V122_tail_sync.csv`` on branch
    ``experiment/score-replay-v11`` (copied locally, e.g. to .tools/v122.csv);
  * ``Features/day_table.parquet`` (day state) and ``Features/shape_daily.parquet``
    (output of experiments/shape_scan.py).

Usage:
  .venv/Scripts/python.exe -B experiments/v164_blend.py --v122 .tools/v122.csv \\
      --out outputs/V164_v122_comp_l0.75 --lam 0.75
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import expit, logit
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
from _daytower import load_state, pooled_auc, rank_normal  # noqa: E402

FAMILY = ("feature080_iqr", "feature106_meanabs", "feature186_kurt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v122", type=Path, required=True, help="V122 submission CSV")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lam", type=float, default=0.75)
    args = parser.parse_args()

    day = load_state()
    span = pd.read_parquet(ROOT / "Features" / "shape_daily.parquet")
    fit_index = day.index[day.index <= 274]

    def oriented(column: str) -> pd.Series:
        score = rank_normal(span[column], fit_index)
        early = day.index[:99]
        if pooled_auc(day, score.loc[early], early.tolist()) < 0.5:
            score = -score
        return score

    composite = sum(oriented(c) for c in FAMILY) / len(FAMILY)

    test = pq.read_table(ROOT / "Test.parquet", columns=["sample_id", "date_enc"]).to_pandas()
    merged = test.merge(pd.read_csv(args.v122), on="sample_id", validate="one_to_one")
    merged["s"] = logit(merged["label"].clip(1e-6, 1 - 1e-6))
    day_level = merged.groupby("date_enc")["s"].mean()
    within = merged["s"] - merged["date_enc"].map(day_level)

    z = composite.reindex(day_level.index)
    z = (z - z.mean()) / z.std()
    blended = day_level + args.lam * day_level.std() * z
    score = merged["date_enc"].map(blended) + within

    template = pd.read_csv(ROOT / "Submission_sample.csv", usecols=["sample_id"])
    out = template.merge(pd.DataFrame({"sample_id": merged["sample_id"],
                                       "label": expit(score.to_numpy())}),
                         on="sample_id", how="left", validate="one_to_one")
    if out["label"].isna().any():
        raise ValueError("missing prediction for some sample_id")
    args.out.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out / "Submission.csv", index=False, float_format="%.6f")
    print(f"lam={args.lam}  day-order corr with V122 = "
          f"{spearmanr(blended, day_level).statistic:+.3f}  "
          f"prob range [{out['label'].min():.4f}, {out['label'].max():.4f}]")


if __name__ == "__main__":
    main()
