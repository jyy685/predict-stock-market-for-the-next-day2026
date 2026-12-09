"""Build a day-tower-only submission from the cached daily feature table.

Why this exists
---------------
The two-tower pipeline in ``two_tower.py`` blends a day score with a within-day ranker. The
evidence from the leaderboard now says the test block behaves like the *training* regime (adding
breadth weight cost 0.029, see the diagnostics document), so the right gauge for model choice is
the rolling folds, and on those the strongest day score is *relative* dispersion -- today's
cross-sectional dispersion measured against its own trailing norm -- rather than the level form.

This script writes a submission whose score is purely that day score, so it can be compared on
the leaderboard without the row tower contributing noise. Requires ``Features/day_table.parquet``
(`python SourceCode/day_features.py`).

Run:
    python -B SourceCode/day_only_submit.py --variant rel20       --out outputs/rel20
    python -B SourceCode/day_only_submit.py --variant blend_rel20 --out outputs/blend_rel20
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import ndtri

ROOT = Path(__file__).resolve().parent.parent
LEVEL = ("chg_iqr", "turn_iqr", "liq_sd")
RELATIVE = {
    "rel10": ("chg_iqr_rel10", "chg_iqr_z10", "liq_sd_z5"),
    "rel20": ("chg_iqr_rel20", "chg_iqr_z20", "turn_iqr_z20", "liq_sd_z20"),
}
# Fraction of weight given to the LEVEL form; the rest goes to the relative form.
BLEND_LEVEL_WEIGHT = {"rel10": 0.0, "rel20": 0.0, "blend_rel20": 0.25}
FEATURES = {"rel10": RELATIVE["rel10"], "rel20": RELATIVE["rel20"],
            "blend_rel20": RELATIVE["rel20"]}


def rank_normal(values: pd.Series, fit_index: pd.Index) -> pd.Series:
    reference = values.loc[fit_index].dropna().to_numpy()
    if len(reference) < 20:
        raise ValueError("fit window too short")
    ordered = np.sort(reference)
    positions = np.searchsorted(ordered, values.to_numpy(), side="right")
    scaled = np.clip((positions - 0.5) / len(ordered), 1e-4, 1 - 1e-4)
    return pd.Series(ndtri(scaled), index=values.index)


def composite(table: pd.DataFrame, columns: tuple[str, ...], fit_index: pd.Index) -> pd.Series:
    return sum(rank_normal(table[c], fit_index) for c in columns) / len(columns)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("rel10", "rel20", "blend_rel20"), default="rel20")
    parser.add_argument("--day-table", type=Path, default=ROOT / "Features" / "day_table.parquet")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "rel20")
    args = parser.parse_args()
    started = time.perf_counter()

    table = pd.read_parquet(args.day_table).set_index("date_enc")
    labelled = table.index[table.index <= 274]
    test_days = sorted(table.index[table.index >= 275])
    level_weight = BLEND_LEVEL_WEIGHT[args.variant]
    relative = composite(table, FEATURES[args.variant], labelled)
    score = (1.0 - level_weight) * relative
    if level_weight > 0:
        score = score + level_weight * composite(table, LEVEL, labelled)
    day_score = score.loc[test_days]
    print(f"variant={args.variant}  test days={len(test_days)}  "
          f"score range=[{day_score.min():.3f}, {day_score.max():.3f}]")

    test = pq.read_table(ROOT / "Test.parquet", columns=["sample_id", "date_enc"]).to_pandas()
    mapping = dict(zip(test_days, 1.0 / (1.0 + np.exp(-day_score.to_numpy()))))
    submission = pd.DataFrame({"sample_id": test["sample_id"],
                               "label": test["date_enc"].map(mapping).astype(np.float64)})
    template = pd.read_csv(ROOT / "Submission_sample.csv", usecols=["sample_id"])
    submission = template.merge(submission, on="sample_id", how="left", validate="one_to_one")
    if submission["label"].isna().any():
        raise ValueError("missing prediction for some sample_id")
    probs = submission["label"].to_numpy()
    if not np.isfinite(probs).all() or np.any((probs <= 0) | (probs >= 1)):
        raise ValueError("probabilities outside (0, 1)")

    args.out.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.out / "Submission.csv", index=False, float_format="%.6f")
    meta = {"variant": args.variant, "day_features": list(FEATURES[args.variant]),
            "level_weight": level_weight, "test_days": len(test_days),
            "prob_min": float(probs.min()), "prob_median": float(np.median(probs)),
            "prob_mean": float(probs.mean()), "prob_max": float(probs.max()),
            "rows": int(len(submission)), "elapsed_seconds": round(time.perf_counter() - started, 1)}
    (args.out / "day_only_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"saved {args.out / 'Submission.csv'}: {meta}")


if __name__ == "__main__":
    main()

