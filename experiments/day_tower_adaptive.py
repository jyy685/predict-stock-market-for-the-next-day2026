"""Adaptive day tower: let the panel tell us which breadth regime it is in.

The fixed-sign day scores cannot win on both sides of the regime break. On the dense train
folds market breadth shows no persistence (lag-1 rank correlation ~ -0.04) and on validation it
shows +0.59, so a positive breadth weight wins validation and loses the train folds while a
negative weight does the reverse.

But the panel already contains a leak-free regime probe: `up_lag0..4` are five consecutive
sessions of every stock's realised flag, so the cross-sectional correlation between adjacent
lags measures how persistent the current market state is, on every day, test days included.
This script multiplies the breadth score by a *trailing* function of that probe and asks
whether the day tower can then be positive in every block.

Run: python -B experiments/day_tower_adaptive.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import logit, ndtri
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
BLOCKS = (("B", 100, 149), ("C", 150, 199), ("D", 200, 249), ("E", 250, 274))
TRAIN_BLOCKS = BLOCKS[:3]
LAGS = [f"up_lag{i}" for i in range(5)]
DECAY = 0.5


def persistence(split: str) -> pd.Series:
    """Trailing market-state persistence estimated from consecutive label lags."""
    df = pq.read_table(ROOT / f"{split}.parquet", columns=["date_enc", *LAGS]).to_pandas()
    frame = pd.DataFrame({f"l{k}": df[f"up_lag{k}"].to_numpy(dtype=np.float64) for k in range(5)})
    frame["d"] = df["date_enc"].to_numpy()
    frame = frame[(frame[[f"l{k}" for k in range(5)]] >= 0).all(axis=1)]

    def stats(group: pd.DataFrame) -> float:
        values = []
        for k in range(4):
            a = group[f"l{k}"].to_numpy()
            b = group[f"l{k + 1}"].to_numpy()
            if a.std() > 1e-9 and b.std() > 1e-9:
                values.append(float(np.corrcoef(a, b)[0, 1]))
        return float(np.mean(values)) if values else np.nan

    series = frame.groupby("d").apply(stats, include_groups=False)
    series.index.name = "date_enc"
    return series


def load_days() -> pd.DataFrame:
    day = pd.read_parquet(ROOT / "Features" / "day_table.parquet").set_index("date_enc")
    day = day.loc[day.index <= BLOCKS[-1][2]].copy()
    day["target"] = logit(day["rate"].clip(1e-6, 1 - 1e-6))
    ac = pd.concat([persistence("Train"), persistence("Validation")])
    day["ac"] = ac.reindex(day.index)
    day["ac_smooth20"] = day["ac"].rolling(20, min_periods=5).mean()
    day["ac_smooth10"] = day["ac"].rolling(10, min_periods=4).mean()
    return day


def rank_normal(values: pd.Series, fit_index: pd.Index) -> pd.Series:
    reference = values.loc[fit_index].dropna().to_numpy()
    ordered = np.sort(reference)
    positions = np.searchsorted(ordered, values.to_numpy(), side="right")
    scaled = np.clip((positions - 0.5) / len(ordered), 1e-4, 1 - 1e-4)
    return pd.Series(ndtri(scaled), index=values.index)


def pooled_auc(day: pd.DataFrame, score: pd.Series, lo: int, hi: int) -> float:
    mask = (day.index >= lo) & (day.index <= hi)
    counts = day.loc[mask, "n"].to_numpy(dtype=np.int64)
    sums = np.rint((day.loc[mask, "rate"] * day.loc[mask, "n"]).to_numpy(dtype=np.float64))
    labels = np.concatenate([np.concatenate([np.ones(int(s)), np.zeros(int(c - s))])
                             for s, c in zip(sums, counts)])
    values = score.loc[day.index[mask]].to_numpy(dtype=np.float64)
    return float(roc_auc_score(labels, np.repeat(values, counts)))


DISPERSION = {
    "disp4": ["chg_iqr", "turn_iqr", "liq_sd", "chg_sd"],
    "disp3": ["chg_iqr", "turn_iqr", "liq_sd"],
    "strict5": ["high_ratio_sd", "chg_q90", "high_ratio_mean"],
}
GATES = {
    "fixed": lambda column: pd.Series(1.0, index=column.index),
    "sign": lambda column: np.sign(column).fillna(0.0),
    "tanh_0.05": lambda column: np.tanh(column / 0.05),
    "clip_0.10": lambda column: (column / 0.10).clip(0.0, 1.0),
    "clip_0.20": lambda column: (column / 0.20).clip(0.0, 1.0),
}


def build_score(day: pd.DataFrame, disp: list[str], gate: str, gate_column: str,
                weight_disp: float, weight_breadth: float, fit_index: pd.Index) -> pd.Series:
    dispersion = sum(rank_normal(day[c], fit_index) for c in disp) / len(disp)
    breadth = sum(DECAY ** k * day[f"breadth_prev{k}"] for k in range(5))
    breadth = rank_normal(breadth, fit_index)
    multiplier = GATES[gate](day[gate_column])
    return weight_disp * dispersion + weight_breadth * multiplier * breadth


def main() -> None:
    day = load_days()
    print("ac_mean by block: " + " ".join(
        f"{name}={day.loc[(day.index >= lo) & (day.index <= hi), 'ac'].mean():+.4f}"
        for name, lo, hi in BLOCKS))

    results = {}
    for disp_name, disp in DISPERSION.items():
        for gate_column in ("ac", "ac_smooth10", "ac_smooth20"):
            for gate in GATES:
                if gate == "fixed" and gate_column != "ac":
                    continue
                for weight_disp in (1.0, 0.5):
                    for weight_breadth in (0.0, 0.25, 0.5, 1.0):
                        key = f"{disp_name}|{gate_column}|{gate}|d{weight_disp:g}_b{weight_breadth:g}"
                        blocks = {}
                        for name, lo, hi in BLOCKS:
                            fit_index = day.index[day.index <= lo - 2]
                            score = build_score(day, disp, gate, gate_column,
                                                weight_disp, weight_breadth, fit_index)
                            blocks[name] = round(pooled_auc(day, score, lo, hi), 5)
                        rolling = [blocks[n] for n, _, _ in TRAIN_BLOCKS]
                        results[key] = {
                            "dispersion": disp_name, "gate_column": gate_column, "gate": gate,
                            "weight_disp": weight_disp, "weight_breadth": weight_breadth,
                            "blocks": blocks,
                            "roll_mean": round(float(np.mean(rolling)), 5),
                            "roll_worst": round(float(np.min(rolling)), 5),
                            "val": blocks["E"],
                            "min_all": round(float(min(rolling + [blocks["E"]])), 5)}

    frame = pd.DataFrame({k: {**v["blocks"], "roll_mean": v["roll_mean"],
                              "roll_worst": v["roll_worst"], "min_all": v["min_all"]}
                          for k, v in results.items()}).T
    frame = frame.sort_values("roll_mean", ascending=False)
    print("\nTop 15 by rolling mean (baseline roll=0.54350, val=0.54973):")
    print(frame.head(15).to_string(float_format=lambda v: f"{v:+.4f}"))

    print("\nTop 10 by min(all blocks):")
    print(frame.sort_values("min_all", ascending=False).head(10)
          .to_string(float_format=lambda v: f"{v:+.4f}"))

    # Gate diagnostics: does the regime probe line up with the realised sign of persistence?
    print("\nRegime probe vs realised breadth persistence (spearman of b0 with rate, per block):")
    for name, lo, hi in BLOCKS:
        mask = (day.index >= lo) & (day.index <= hi)
        rho = spearmanr(day.loc[mask, "breadth_prev0"], day.loc[mask, "rate"]).statistic
        ac = day.loc[mask, "ac_smooth20"].mean()
        print(f"  {name}: sign(b0,rate)={rho:+.3f}  trailing ac(20) mean={ac:+.4f}")

    out = ROOT / "experiments" / "day_tower_adaptive.json"
    out.write_text(json.dumps({"variants": results,
                               "note": "gate columns ac/ac_smoothN are trailing label-lag statistics, "
                                       "computable on test days"}, indent=1), encoding="utf-8")
    print(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
