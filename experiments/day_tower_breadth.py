"""Compare day-tower definitions by pooled AUC on every period, including the fit-window rule.

Only label-lag breadth is used, because the panel's day-level direction is already removed by
per-day standardisation: `up_lag0..4` are the previous five sessions' realised up/down flags,
so their cross-sectional means rebuild the market's recent breadth no matter how the calendar
samples days. Each definition is calibrated to a logit scale on days <= first-2 and then
broadcast to rows, which is exactly the pooled metric a water-level-only model would earn.

Run: python -B experiments/day_tower_breadth.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
ROLLING_FOLDS = ((100, 149), (150, 199), (200, 249))
OFFICIAL_FOLD = (250, 274)
LAGS = [f"up_lag{i}" for i in range(5)]


def build() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    table = pd.DataFrame()
    rows = {}
    for split in ("Train", "Validation"):
        df = pq.read_table(ROOT / f"{split}.parquet",
                           columns=["date_enc", *LAGS, "label"]).to_pandas()
        rows[split] = df
        day = pd.DataFrame(index=np.sort(df["date_enc"].unique()))
        for k in range(5):
            day[f"b{k}"] = (df[f"up_lag{k}"] == 1).groupby(df["date_enc"]).mean()
        day["n"] = df.groupby("date_enc").size()
        day["rate"] = df.groupby("date_enc")["label"].mean()
        table = pd.concat([table, day])
    table.index.name = "date_enc"
    return table, rows


def variants() -> dict[str, dict[int, float]]:
    out = {
        "b0": {0: 1.0},
        "b0b1": {0: 1.0, 1: 1.0},
        "decay0.3": {k: 0.3 ** k for k in range(5)},
        "decay0.5": {k: 0.5 ** k for k in range(5)},
        "decay0.8": {k: 0.8 ** k for k in range(5)},
        "equal5": {k: 1.0 for k in range(5)},
        "momentum2": {0: 1.0, 1: -1.0},
        "reversal_b0": {0: -1.0},
        "reversal_b0b1": {0: -1.0, 1: -1.0},
    }
    return out


def pooled_auc(frame: pd.DataFrame, day_values: pd.Series, days: list[int]) -> float:
    scores = frame["date_enc"].map(day_values.reindex(days).to_dict()).to_numpy(dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("missing day score")
    return float(roc_auc_score(frame["label"].to_numpy(), scores))


def main() -> None:
    table, rows = build()
    train, val = rows["Train"], rows["Validation"]
    print(f"days: train={len(train['date_enc'].unique())} val={len(val['date_enc'].unique())}")

    results = {}
    for name, weights in variants().items():
        norm = sum(abs(w) for w in weights.values())
        raw = sum(w * table[f"b{k}"] for k, w in weights.items()) / norm
        entry = {}
        for first, last in (*ROLLING_FOLDS, OFFICIAL_FOLD):
            official = first == OFFICIAL_FOLD[0]
            period = "official" if official else f"{first}-{last}"
            fit = raw.index[raw.index <= first - 2]
            centre, scale = raw.loc[fit].mean(), raw.loc[fit].std()
            standard = (raw - centre) / (scale if scale > 1e-9 else 1.0)
            frame = val if official else train.loc[train["date_enc"].between(first, last)]
            days = sorted(frame["date_enc"].unique())
            auc = pooled_auc(frame, standard, days)
            rho = float(spearmanr(standard.reindex(days).to_numpy(),
                                  table.loc[days, "rate"].to_numpy()).statistic)
            entry[period] = {"pooled_auc": round(auc, 5), "spearman": round(rho, 4)}
        rolling = [entry[f"{a}-{b}"]["pooled_auc"] for a, b in ROLLING_FOLDS]
        entry["rolling_mean"] = round(float(np.mean(rolling)), 5)
        entry["rolling_worst"] = round(float(np.min(rolling)), 5)
        results[name] = entry

    frame = pd.DataFrame({k: {"B": v["100-149"]["pooled_auc"], "C": v["150-199"]["pooled_auc"],
                              "D": v["200-249"]["pooled_auc"], "E": v["official"]["pooled_auc"],
                              "roll_mean": v["rolling_mean"], "roll_worst": v["rolling_worst"],
                              "E_rho": v["official"]["spearman"]} for k, v in results.items()}).T
    frame = frame.sort_values("E", ascending=False)
    print("\nPooled AUC of pure water-level models:")
    print(frame.to_string(float_format=lambda v: f"{v:+.4f}"))

    out = ROOT / "experiments" / "day_tower_breadth.json"
    out.write_text(json.dumps({"variants": results}, indent=1), encoding="utf-8")
    print(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
