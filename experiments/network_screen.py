"""Screen the daily network-structure features against next-day market breadth.

Same discipline as the earlier day-tower screens: a feature must (a) keep the sign of its
association with next-day breadth across the three train folds after detrending, (b) not be
dominated by a calendar trend, and (c) actually lift the pooled AUC of the shipped day score on
the rolling folds without hurting validation.

Churn columns (``*_new_share``, ``*_w_corr``, ``*_w_absdiff``) are reported separately: they are
measured against the previous *panel* day, which is one session in train/validation but >=12
sessions on test, so they are not calendar-comparable and are diagnostics only.

Run: python -B experiments/network_screen.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _daytower import (BLOCKS, TRAIN_BLOCKS, block_stats, fixed_gate_score,  # noqa: E402
                       load_state, pooled_auc, rank_normal)

MAX_TREND = 0.30
WEIGHTS = (0.05, 0.10, 0.15, 0.20, 0.30)
BASELINE = {"rolling_mean_pooled": 0.54350, "rolling_worst_pooled": 0.52643,
            "val_pooled": 0.54973}


def main() -> None:
    source = ROOT / "Features" / "network_daily.csv"
    if not source.exists():
        raise SystemExit("run experiments/network_structure.py first")
    network = pd.read_csv(source).set_index("date_enc")
    day = load_state()
    day = day.join(network, how="left")
    missing = network.columns[network.notna().any()].difference(day.columns)
    if len(missing):
        raise ValueError(f"merge lost columns: {list(missing)}")
    print(f"network columns joined: {network.shape[1]}; days covered: "
          f"{int(day[network.columns[0]].notna().sum())}/{len(day)}")

    churn_cols = [c for c in network.columns if c.endswith(("_new_share", "_w_corr", "_w_absdiff"))]
    level_cols = [c for c in network.columns if c not in churn_cols]
    print("\nday-to-day variation of the level columns (cv = sd/mean):")
    for column in level_cols:
        values = day[column].dropna()
        if len(values) < 50 or values.mean() == 0:
            continue
        print(f"  {column:26s} mean={values.mean():12.4g} cv={values.std() / abs(values.mean()):.4f}")

    ranked = []
    for column in level_cols:
        series = day[column]
        if series.notna().sum() < 200 or series.nunique() < 12:
            continue
        stats = [block_stats(day, column, lo, hi) for _, lo, hi in TRAIN_BLOCKS]
        partials = np.array([s[0] for s in stats])
        trends = np.array([abs(s[1]) for s in stats])
        if not np.isfinite(partials).all() or not np.isfinite(trends).all():
            continue
        holdout = block_stats(day, column, *BLOCKS[3][1:])
        ranked.append({"feature": column, "partials": partials.tolist(),
                       "train_partial": float(partials.mean()), "max_trend": float(trends.max()),
                       "holdout_partial": None if not np.isfinite(holdout[0]) else round(holdout[0], 4),
                       "sign_consistent": bool(partials.min() > 0 or partials.max() < 0),
                       "passes_gate": bool((partials.min() > 0 or partials.max() < 0)
                                           and trends.max() <= MAX_TREND)})
    ranked.sort(key=lambda r: -abs(r["train_partial"]))
    print("\nlevel columns, trend-controlled association with next-day breadth:")
    for entry in ranked[:16]:
        flag = "PASS" if entry["passes_gate"] else ("mixed" if not entry["sign_consistent"] else "trend")
        print(f"  {entry['feature']:26s} {flag:6s} partial={entry['train_partial']:+.3f} "
              f"trend<={entry['max_trend']:.2f} " + " ".join(f"{v:+.2f}" for v in entry["partials"])
              + f"  E={entry['holdout_partial']}")

    print("\nchurn columns (diagnostic only; not calendar-comparable on test):")
    for column in churn_cols:
        value = day[column].dropna()
        if len(value) < 50:
            continue
        rho = day[[column, "target"]].dropna()
        corr = spearmanr(rho[column], rho["target"]).statistic
        print(f"  {column:26s} mean={value.mean():.4f} cv={value.std() / max(abs(value.mean()), 1e-9):.4f}"
              f"  raw rank corr with target={corr:+.3f}")

    passing = [e for e in ranked if e["passes_gate"]]
    print(f"\nlevel columns passing the sign/trend gate: {len(passing)}")
    variants = {}
    for entry in passing[:6]:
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
    print(f"\nshipped day score reference: {base_rows} roll_mean={np.mean(rolling):.4f}")

    if variants:
        frame = pd.DataFrame(variants).T.sort_values("roll_mean", ascending=False)
        print("\nshipped score + w * network column:")
        print(frame.head(12).to_string(float_format=lambda v: f"{v:+.4f}"))
        passing_variants = frame[frame["gates_passed"].astype(bool)]
        print(f"\nvariants passing the three pooled gates: {len(passing_variants)}")
        if len(passing_variants):
            print(passing_variants.head(8).to_string(float_format=lambda v: f"{v:+.4f}"))

    out = ROOT / "experiments" / "network_screen.json"
    out.write_text(json.dumps({"ranked": ranked, "variants": variants,
                               "shipped_reference": base_rows,
                               "churn_columns": churn_cols,
                               "baseline": BASELINE, "max_trend": MAX_TREND},
                              indent=1), encoding="utf-8")
    print(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
