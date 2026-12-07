"""Pick the day-tower blend that a two-tower model should ship.

Two day-level channels survived every earlier screen, and they behave very differently:

* **breadth persistence** -- `breadth_prev0..4` are the cross-sectional means of the label lags,
  i.e. the market's last five sessions of realised breadth. On the validation block the day's
  up-rate has a lag-1 rank correlation of +0.57 with the previous session, so a positive-weight
  breadth score orders validation days almost perfectly (pooled AUC ~0.73). In the older train
  block there is no persistence at all (lag-1 ~= -0.04), so the same score is worth ~0.49.
* **stationary dispersion** -- cross-sectional dispersion of the day's standardised returns and
  turnover, expressed relative to the fit window rather than a rolling panel window (test days
  are >=12 sessions apart, so a panel-rolling window would mean something different there).
  This channel is positive in *every* block, including the three train folds (pooled 0.53-0.58).

The blend therefore needs both: dispersion carries the train-like regimes, breadth carries the
validation-like regime, and neither is harmful in the other.

Run: python -B experiments/day_tower_ship.py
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
DISPERSION = ["chg_iqr", "turn_iqr", "liq_sd", "chg_sd"]
DECAY = 0.5
WEIGHTS_D = (0.0, 0.5, 1.0, 1.5, 2.0)
WEIGHTS_B = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)


def build_tables() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    rows, day = {}, []
    for split in ("Train", "Validation"):
        df = pq.read_table(ROOT / f"{split}.parquet",
                           columns=["date_enc", *LAGS, "label",
                                    "feature011", "feature013", "feature014"]).to_pandas()
        rows[split] = df
        table = pd.DataFrame(index=np.sort(df["date_enc"].unique()))
        table.index.name = "date_enc"
        grouped = df.groupby("date_enc", sort=True)
        for k in range(5):
            table[f"b{k}"] = (df[f"up_lag{k}"] == 1).groupby(df["date_enc"]).mean()
        for name, series in (("chg_iqr", df["feature013"]), ("turn_iqr", df["feature011"]),
                             ("liq_sd", df["feature014"]), ("chg_sd", df["feature013"])):
            grouped = series.groupby(df["date_enc"], sort=True)
            table[name] = (grouped.quantile(0.75) - grouped.quantile(0.25)
                           if name.endswith("iqr") else grouped.std())
        table["n"] = df.groupby("date_enc").size()
        table["rate"] = df.groupby("date_enc")["label"].mean()
        day.append(table)
    combined = pd.concat(day)
    combined.index.name = "date_enc"
    return combined, rows


def rank_normal(values: pd.Series, fit_index: pd.Index) -> pd.Series:
    """Map onto standard normal using only the fit-window empirical distribution."""
    reference = values.loc[fit_index].dropna().to_numpy()
    if len(reference) < 20:
        raise ValueError("fit window too short for rank normalisation")
    ordered = np.sort(reference)
    positions = np.searchsorted(ordered, values.to_numpy(), side="right")
    scaled = (positions - 0.5) / len(ordered)
    scaled = np.clip(scaled, 1e-4, 1 - 1e-4)
    from scipy.special import ndtri
    return pd.Series(ndtri(scaled), index=values.index)


def pooled_auc(frame: pd.DataFrame, day_values: pd.Series, days: list[int]) -> float:
    scores = frame["date_enc"].map(day_values.reindex(days).to_dict()).to_numpy(dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("missing day score")
    return float(roc_auc_score(frame["label"].to_numpy(), scores))


def main() -> None:
    day, rows = build_tables()
    train, val = rows["Train"], rows["Validation"]

    print("Per-block rank correlation with the day's up-rate (levels, no rolling window):")
    blocks = (("B", 100, 149), ("C", 150, 199), ("D", 200, 249), ("E", 250, 274))
    for column in [*DISPERSION, "b0", "b1"]:
        values = []
        for _, lo, hi in blocks:
            mask = (day.index >= lo) & (day.index <= hi)
            values.append(spearmanr(day.loc[mask, column], day.loc[mask, "rate"]).statistic)
        print(f"  {column:10s} " + " ".join(f"{n}={v:+.3f}" for (n, _, _), v in zip(blocks, values)))

    grid = {}
    for w_d in WEIGHTS_D:
        for w_b in WEIGHTS_B:
            per_period = {}
            for first, last in (*ROLLING_FOLDS, OFFICIAL_FOLD):
                official = first == OFFICIAL_FOLD[0]
                period = "official" if official else f"{first}-{last}"
                fit_index = day.index[day.index <= first - 2]
                dispersion = sum(rank_normal(day[c], fit_index) for c in DISPERSION) / len(DISPERSION)
                breadth = sum(DECAY ** k * day[f"b{k}"] for k in range(5))
                breadth = rank_normal(breadth, fit_index)
                score = w_d * dispersion + w_b * breadth
                frame = val if official else train.loc[train["date_enc"].between(first, last)]
                days = sorted(frame["date_enc"].unique())
                per_period[period] = round(pooled_auc(frame, score, days), 5)
            rolling = [per_period[f"{a}-{b}"] for a, b in ROLLING_FOLDS]
            grid[f"d{w_d:g}_b{w_b:g}"] = {
                **per_period,
                "roll_mean": round(float(np.mean(rolling)), 5),
                "roll_worst": round(float(np.min(rolling)), 5),
                "min_all": round(float(min(rolling + [per_period["official"]])), 5)}
    frame = pd.DataFrame(grid).T
    print("\nPooled AUC grid (dispersion weight x breadth weight):")
    print(frame.to_string(float_format=lambda v: f"{v:+.4f}"))

    ranked = frame.sort_values("min_all", ascending=False)
    print("\nBest by worst-block AUC (robust choice):")
    print(ranked.head(6).to_string(float_format=lambda v: f"{v:+.4f}"))

    out = ROOT / "experiments" / "day_tower_ship.json"
    out.write_text(json.dumps({"dispersion_features": DISPERSION, "breadth_decay": DECAY,
                               "grid": grid}, indent=1), encoding="utf-8")
    print(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
