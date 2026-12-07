"""Test the network's *cross-sectional tilt* as a day-level signal.

The level summaries of the graph are useless for timing: the graph barely changes, and every
level column is dominated by a calendar trend (see network_screen.py). But there is a
calendar-free structural signal the project never looked at -- how the day's returns line up
with network centrality:

    tilt_r = corr(return_i, log1p(degree_i))            for r in shareholder / industry / analyst
    spread_r = mean(return | top-decile degree) - mean(return | bottom-decile degree)

Both use only same-day information, so they mean the same thing on dense train days and on
sparse test days. Economically they say whether the market leaned toward well-connected names
(the "leaders") or toward peripheral ones, which is a rotation regime rather than a level.

Screen: trend-controlled association with next-day breadth per block, then whether adding the
tilt to the shipped day score lifts pooled AUC without hurting validation.

Run: python -B experiments/network_tilt.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _daytower import (BLOCKS, TRAIN_BLOCKS, block_stats, fixed_gate_score,  # noqa: E402
                       load_state, pooled_auc, rank_normal)

MAX_TREND = 0.30
WEIGHTS = (0.05, 0.10, 0.15, 0.20, 0.30)
CENTRALITY = {"sh": "sh_deg", "ind": "ind_deg", "ana": "ana_deg"}
BASELINE = {"rolling_mean_pooled": 0.54350, "rolling_worst_pooled": 0.52643,
            "val_pooled": 0.54973}


def build_tilt() -> pd.DataFrame:
    frames = []
    for split in ("Train", "Validation", "Test"):
        cols = ["date_enc", "Stk_enc", "feature013"]
        panel = pq.read_table(ROOT / f"{split}.parquet", columns=cols).to_pandas()
        need = ["date_enc", "Stk_enc", *CENTRALITY.values()]
        network = pq.read_table(ROOT / "Features" / "network_features.parquet",
                                columns=need).to_pandas()
        frames.append(panel.merge(network, on=["date_enc", "Stk_enc"], how="inner",
                                  validate="one_to_one"))
    panel = pd.concat(frames, ignore_index=True)
    print(f"panel rows for tilt: {len(panel):,}; days={panel['date_enc'].nunique()}")

    rows = {}
    for day, group in panel.groupby("date_enc", sort=True):
        entry = {}
        ret = group["feature013"].to_numpy(dtype=np.float64)
        for prefix, column in CENTRALITY.items():
            degree = np.log1p(group[column].to_numpy(dtype=np.float64))
            ok = np.isfinite(ret) & np.isfinite(degree)
            if ok.sum() > 100 and ret[ok].std() > 1e-12 and degree[ok].std() > 1e-12:
                entry[f"tilt_{prefix}"] = float(np.corrcoef(ret[ok], degree[ok])[0, 1])
            else:
                entry[f"tilt_{prefix}"] = np.nan
            if ok.sum() > 100:
                cut_hi = np.quantile(degree[ok], 0.90)
                cut_lo = np.quantile(degree[ok], 0.10)
                top = ret[ok][degree[ok] >= cut_hi]
                bottom = ret[ok][degree[ok] <= cut_lo]
                entry[f"spread_{prefix}"] = float(top.mean() - bottom.mean()) if len(top) and len(bottom) else np.nan
            else:
                entry[f"spread_{prefix}"] = np.nan
        rows[day] = entry
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("date_enc")


def main() -> None:
    tilt = build_tilt()
    day = load_state().join(tilt, how="left")
    columns = list(tilt.columns)

    print("\ntrend-controlled association with next-day breadth:")
    ranked = []
    for column in columns:
        stats = [block_stats(day, column, lo, hi) for _, lo, hi in TRAIN_BLOCKS]
        partials = np.array([s[0] for s in stats])
        trends = np.array([abs(s[1]) for s in stats])
        holdout = block_stats(day, column, *BLOCKS[3][1:])
        if not np.isfinite(partials).all():
            continue
        entry = {"feature": column, "partials": partials.tolist(),
                 "train_partial": float(partials.mean()), "max_trend": float(trends.max()),
                 "holdout_partial": None if not np.isfinite(holdout[0]) else round(holdout[0], 4),
                 "passes_gate": bool((partials.min() > 0 or partials.max() < 0)
                                     and trends.max() <= MAX_TREND)}
        ranked.append(entry)
        print(f"  {column:14s} {'PASS' if entry['passes_gate'] else 'no  '} "
              f"partial={entry['train_partial']:+.3f} trend<={entry['max_trend']:.2f} "
              + " ".join(f"{v:+.2f}" for v in entry["partials"])
              + f"  E={entry['holdout_partial']}")

    passing = [e for e in ranked if e["passes_gate"]]
    print(f"\ncolumns passing the sign/trend gate: {len(passing)}")

    variants = {}
    for entry in (passing or ranked)[:4]:
        column = entry["feature"]
        for weight in WEIGHTS:
            rows = {}
            for name, lo, hi in BLOCKS:
                fit_index = day.index[day.index <= lo - 2]
                eval_index = day.index[(day.index >= lo) & (day.index <= hi)]
                base = fixed_gate_score(day, fit_index)
                extra = rank_normal(day[column], fit_index).fillna(0.0)
                score = (base + weight * extra).loc[eval_index]
                rows[name] = round(pooled_auc(day, score, eval_index.tolist()), 5)
            rolling = [rows[n] for n, _, _ in TRAIN_BLOCKS]
            variants[f"{column}_w{weight:g}"] = {
                **rows, "roll_mean": round(float(np.mean(rolling)), 5),
                "roll_worst": round(float(np.min(rolling)), 5),
                "min_all": round(float(min(rolling + [rows["E"]])), 5),
                "gates_passed": bool(np.mean(rolling) > BASELINE["rolling_mean_pooled"]
                                     and np.min(rolling) > BASELINE["rolling_worst_pooled"]
                                     and rows["E"] > BASELINE["val_pooled"])}

    base_rows = {}
    for name, lo, hi in BLOCKS:
        fit_index = day.index[day.index <= lo - 2]
        eval_index = day.index[(day.index >= lo) & (day.index <= hi)]
        base_rows[name] = round(pooled_auc(day, fixed_gate_score(day, fit_index).loc[eval_index],
                                           eval_index.tolist()), 5)
    rolling = [base_rows[n] for n, _, _ in TRAIN_BLOCKS]
    print(f"shipped day score: {base_rows} roll_mean={np.mean(rolling):.4f}")

    if variants:
        frame = pd.DataFrame(variants).T.sort_values("roll_mean", ascending=False)
        print("\nshipped score + w * tilt:")
        print(frame.head(10).to_string(float_format=lambda v: f"{v:+.4f}"))
        print(f"\npassing the three pooled gates: {int(frame['gates_passed'].sum())}")

    out = ROOT / "experiments" / "network_tilt.json"
    out.write_text(json.dumps({"ranked": ranked, "variants": variants,
                               "shipped_reference": base_rows, "baseline": BASELINE},
                              indent=1), encoding="utf-8")
    print(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
