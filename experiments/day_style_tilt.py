"""Style-factor tilts as day-level predictors of next-day breadth.

Why this is worth a fresh look
------------------------------
An earlier attempt at a "size tilt" used the z-scored market value (`feature012`) as a weight.
That is wrong: z-scores are signed and do not sum to one, so the resulting number was noise.
The correct object is the day's *style-factor return* -- average standardised return of small
caps minus large caps -- measured on ranks, which the per-day standardisation does preserve.

Style rotation is a plausible day-level channel. Breadth (the share of stocks that close up) is
an equal-weighted concept, so a day when small caps lead is mechanically a high-breadth day, and
style momentum is known to persist over days to weeks. None of this needs cross-day panel
shifts, so it stays valid on sparse test days.

Constructed per day (all same-day, calendar-free):
    size_tilt    mean(z_return | size rank top 20%) - mean(z_return | bottom 20%)
    size_corr    rank correlation between z_return and size rank
    turn_tilt    rank correlation between z_return and turnover rank
    liq_tilt     rank correlation between z_return and liquidity rank
    winner_tilt  rank correlation between z_return and the 5-day up count
plus 1-5 day lags and a 5-day mean of the size tilt.

Run: python -B experiments/day_style_tilt.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _daytower import (BLOCKS, TRAIN_BLOCKS, block_stats, dispersion_score,  # noqa: E402
                       fixed_gate_score, load_state, pooled_auc, rank_normal)

MAX_TREND = 0.30
WEIGHTS = (0.05, 0.10, 0.15, 0.20, 0.30)
BASELINE = {"rolling_mean_pooled": 0.54350, "rolling_worst_pooled": 0.52643,
            "val_pooled": 0.54973}


def build_tilts() -> pd.DataFrame:
    frames = []
    for split in ("Train", "Validation", "Test"):
        columns = ["date_enc", "Stk_enc", "feature011", "feature012", "feature013", "feature014",
                   *[f"up_lag{i}" for i in range(5)]]
        frames.append(pq.read_table(ROOT / f"{split}.parquet", columns=columns).to_pandas())
    panel = pd.concat(frames, ignore_index=True)
    print(f"panel rows: {len(panel):,}; days={panel['date_enc'].nunique()}")

    rows = {}
    for day, group in panel.groupby("date_enc", sort=True):
        ret = group["feature013"].to_numpy(dtype=np.float64)
        ok = np.isfinite(ret)
        if ok.sum() < 200:
            continue
        n = ok.sum()
        entry = {}
        size = group["feature012"].to_numpy(dtype=np.float64)[ok]
        size_rank = rankdata(size) / n
        top, bottom = size_rank >= 0.8, size_rank <= 0.2
        entry["size_tilt"] = float(ret[ok][top].mean() - ret[ok][bottom].mean()) if top.any() and bottom.any() else np.nan
        for name, column in (("size_corr", "feature012"), ("turn_tilt", "feature011"),
                             ("liq_tilt", "feature014")):
            x = group[column].to_numpy(dtype=np.float64)[ok]
            entry[name] = float(spearmanr(ret[ok], x).statistic) if np.std(x) > 1e-12 else np.nan
        upcount = group[[f"up_lag{i}" for i in range(5)]].to_numpy(dtype=np.float64)[ok]
        valid = (upcount >= 0).all(axis=1)
        if valid.sum() > 200:
            entry["winner_tilt"] = float(spearmanr(ret[ok][valid], upcount[valid].sum(axis=1)).statistic)
        else:
            entry["winner_tilt"] = np.nan
        rows[day] = entry

    tilt = pd.DataFrame.from_dict(rows, orient="index").rename_axis("date_enc")
    for column in ("size_tilt", "size_corr", "turn_tilt", "liq_tilt", "winner_tilt"):
        for lag in (1, 2, 3, 5):
            tilt[f"{column}_lag{lag}"] = tilt[column].shift(lag)
    tilt["size_tilt_ma5"] = tilt["size_tilt"].rolling(5).mean()
    tilt["size_tilt_ma10"] = tilt["size_tilt"].rolling(10).mean()
    return tilt


def main() -> None:
    tilt = build_tilts()
    day = load_state().join(tilt, how="left")
    columns = list(tilt.columns)

    print("\ntrend-controlled association with next-day breadth:")
    ranked = []
    for column in columns:
        stats = [block_stats(day, column, lo, hi) for _, lo, hi in TRAIN_BLOCKS]
        partials = np.array([s[0] for s in stats])
        trends = np.array([abs(s[1]) for s in stats])
        if not np.isfinite(partials).all():
            continue
        holdout = block_stats(day, column, *BLOCKS[3][1:])
        entry = {"feature": column, "partials": partials.round(3).tolist(),
                 "train_partial": float(partials.mean()), "max_trend": float(trends.max()),
                 "holdout": None if not np.isfinite(holdout[0]) else round(holdout[0], 4),
                 "passes_gate": bool((partials.min() > 0 or partials.max() < 0)
                                     and trends.max() <= MAX_TREND)}
        ranked.append(entry)
    ranked.sort(key=lambda e: -abs(e["train_partial"]))
    for entry in ranked[:14]:
        flag = "PASS" if entry["passes_gate"] else "no  "
        print(f"  {flag} {entry['feature']:20s} partial={entry['train_partial']:+.3f} "
              f"trend<={entry['max_trend']:.2f} " + " ".join(f"{v:+.2f}" for v in entry["partials"])
              + f"  E={entry['holdout']}")

    passing = [e for e in ranked if e["passes_gate"]]
    print(f"\ncolumns passing the sign/trend gate: {len(passing)}")

    # Does adding a tilt to the shipped day score help on the four blocks?
    variants = {}
    for entry in (passing or ranked)[:5]:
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

    reference = {}
    for name, lo, hi in BLOCKS:
        fit_index = day.index[day.index <= lo - 2]
        eval_index = day.index[(day.index >= lo) & (day.index <= hi)]
        reference[name] = round(pooled_auc(day, fixed_gate_score(day, fit_index).loc[eval_index],
                                           eval_index.tolist()), 5)
    print(f"\nshipped day score: {reference}")
    if variants:
        frame = pd.DataFrame(variants).T.sort_values("roll_mean", ascending=False)
        print("\nshipped + w * style tilt:")
        print(frame.head(10).to_string(float_format=lambda v: f"{v:+.4f}"))
        print(f"variants passing the three pooled gates: {int(frame['gates_passed'].sum())}")

    out = ROOT / "experiments" / "day_style_tilt.json"
    out.write_text(json.dumps({"ranked": ranked, "variants": variants,
                               "shipped_reference": reference}, indent=1), encoding="utf-8")
    print(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
