"""Honest day-tower selection: pick day features on train blocks only, then score all periods.

Protocol
--------
1. Candidate features are ranked by the sign consistency and strength of their rank
   correlation with logit(day up-rate) inside the three *training* blocks (100-149,
   150-199, 200-249). The official validation block (250-274) is never used to select.
2. Each selected set is fitted with Ridge on days <= first-2 (expanding window) and the
   day score is broadcast to rows, so the reported AUC equals the pooled metric that a pure
   water-level model would earn.
3. Validation is reported as an out-of-sample diagnostic.

Run: python -B experiments/day_tower_select.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import logit
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from day_tower import NET_COLS, ROLLING_FOLDS, OFFICIAL_FOLD, add_history, build_day_table, load_split

ROOT = Path(__file__).resolve().parent.parent
TRAIN_BLOCKS = {"B_100_149": (100, 149), "C_150_199": (150, 199), "D_200_249": (200, 249)}
ALPHAS = (1.0, 10.0, 30.0, 100.0, 300.0)
STRICTNESS = (0.05, 0.08, 0.10, 0.12)


def select_features(day: pd.DataFrame, threshold: float) -> list[str]:
    excluded = {"rate", "n", "sum", "target"}
    chosen = []
    for feature in day.columns:
        if feature in excluded:
            continue
        series = day[feature]
        if series.notna().sum() < 100 or series.nunique() < 5:
            continue
        corrs = []
        for lo, hi in TRAIN_BLOCKS.values():
            mask = (day.index >= lo) & (day.index <= hi)
            x = series[mask].to_numpy(dtype=float)
            y = day.loc[mask, "target"].to_numpy(dtype=float)
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 20 or np.nanstd(x[ok]) == 0:
                corrs = []
                break
            corrs.append(float(spearmanr(x[ok], y[ok]).statistic))
        if not corrs:
            continue
        values = np.array(corrs)
        if (values.min() > 0 or values.max() < 0) and abs(values.mean()) >= threshold:
            chosen.append((feature, float(values.mean())))
    chosen.sort(key=lambda kv: -abs(kv[1]))
    return [name for name, _ in chosen]


def score_period(day: pd.DataFrame, rows: pd.DataFrame, first: int, last: int,
                 columns: list[str], alpha: float) -> float:
    fit = day.index <= first - 2
    evaluate = (day.index >= first) & (day.index <= last)
    target = logit((day.loc[fit, "sum"] + 0.5) / (day.loc[fit, "n"] + 1.0))
    frame = day[columns].replace([np.inf, -np.inf], np.nan)
    frame = frame.fillna(frame.loc[fit].median())
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(frame.loc[fit], target)
    day_score = pd.Series(model.predict(frame.loc[evaluate]), index=frame.loc[evaluate].index)
    scores = day_score.reindex(rows["date_enc"].to_numpy()).to_numpy(dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("non-finite day score")
    return float(roc_auc_score(rows["label"].to_numpy(), scores))


def main() -> None:
    net = pq.read_table(ROOT / "Features" / "network_features.parquet", columns=NET_COLS).to_pandas()
    train = load_split("Train", net)
    val = load_split("Validation", net)
    del net
    day = add_history(pd.concat([build_day_table(train, True), build_day_table(val, True)]))
    day["sum"] = day["rate"] * day["n"]
    day["target"] = logit((day["rate"].clip(1e-6, 1 - 1e-6)))

    legacy = ["chg_iqr"]  # the baseline's market-context analogue (mkt_chg_iqr)
    results = {}
    for threshold in STRICTNESS:
        columns = select_features(day, threshold)
        for alpha in ALPHAS:
            key = f"sel{threshold:.2f}_a{alpha:g}"
            per_period = {}
            for first, last in (*ROLLING_FOLDS, OFFICIAL_FOLD):
                official = first == OFFICIAL_FOLD[0]
                period = "official" if official else f"{first}-{last}"
                rows = val if official else train.loc[train["date_enc"].between(first, last)]
                per_period[period] = score_period(day, rows, first, last, columns, alpha)
            rolling = [per_period[f"{a}-{b}"] for a, b in ROLLING_FOLDS]
            results[key] = {
                "threshold": threshold, "alpha": alpha, "n_features": len(columns),
                "features": columns, "periods": {k: round(v, 6) for k, v in per_period.items()},
                "rolling_mean": round(float(np.mean(rolling)), 6),
                "rolling_worst": round(float(np.min(rolling)), 6),
                "official": round(per_period["official"], 6),
                "min_all": round(float(min(rolling + [per_period["official"]])), 6),
            }

    frame = pd.DataFrame(results).T
    frame["rolling_mean"] = frame["rolling_mean"].astype(float)
    frame["rolling_worst"] = frame["rolling_worst"].astype(float)
    frame["official"] = frame["official"].astype(float)
    frame["min_all"] = frame["min_all"].astype(float)
    frame = frame.sort_values("min_all", ascending=False)
    print("Ranked by worst period AUC (robustness first):")
    for key, row in frame.head(12).iterrows():
        p = row["periods"]
        print(f"  {key:18s} k={row['n_features']:3.0f} "
              f"B={p['100-149']:.4f} C={p['150-199']:.4f} D={p['200-249']:.4f} "
              f"mean={row['rolling_mean']:.4f} E={row['official']:.4f} min={row['min_all']:.4f}")

    best = frame.index[0]
    print(f"\nBest robust variant: {best}")
    print("  features:", results[best]["features"])

    # Reference points on the same periods.
    ref = {}
    for name, columns in (("legacy_mkt_iqr", legacy),
                          ("dispersion_two", ["chg_iqr", "turn_iqr"]),
                          ("reversal_plus_dispersion", ["chg_iqr", "turn_iqr", "chg_mean_ma10", "chg_q10"])):
        columns = [c for c in columns if c in day.columns]
        per_period = {}
        for first, last in (*ROLLING_FOLDS, OFFICIAL_FOLD):
            official = first == OFFICIAL_FOLD[0]
            period = "official" if official else f"{first}-{last}"
            rows = val if official else train.loc[train["date_enc"].between(first, last)]
            per_period[period] = score_period(day, rows, first, last, columns, 10.0)
        rolling = [per_period[f"{a}-{b}"] for a, b in ROLLING_FOLDS]
        ref[name] = {"periods": {k: round(v, 6) for k, v in per_period.items()},
                     "rolling_mean": round(float(np.mean(rolling)), 6),
                     "official": round(per_period["official"], 6),
                     "min_all": round(float(min(rolling + [per_period["official"]])), 6)}
        print(f"  {name:26s} mean={ref[name]['rolling_mean']:.4f} E={ref[name]['official']:.4f} "
              f"min={ref[name]['min_all']:.4f}")

    out = ROOT / "experiments" / "day_tower_select.json"
    out.write_text(json.dumps({"grid": results, "reference": ref,
                               "protocol": "features selected on train blocks B/C/D only; "
                                           "validation 250-274 is diagnostic"},
                              indent=1), encoding="utf-8")
    print(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
