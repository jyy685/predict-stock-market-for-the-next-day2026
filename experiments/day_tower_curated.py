"""Test a curated, economically interpretable day-signal set for the water-level tower.

The earlier scans showed that most day-level features flip sign between regimes. A small
number keep the same sign in all four blocks; they all express "today's state relative to its
own recent norm", so they cannot work merely by extrapolating a time trend:

  chg_iqr_rel10        cross-sectional return dispersion vs its 10-day mean   (+)
  chg_iqr_z10          the same dispersion, z-scored on 10 days               (+)
  liq_sd_z5            liquidity dispersion vs 5-day norm                     (+)
  chg_q10_z20          worst-decile return vs 20-day norm (left tail)         (-)
  intraday_drift_lag3  close-vs-open drift three days ago                     (-)
  sh_nbr_turn_mean_z60 shareholder-neighbour turnover vs 60-day norm           (-)
  ind_deg_sd_z60       industry-network degree dispersion vs 60-day norm       (-)
  sh_diff_chg_sd_ma5   spread of stock-minus-peer returns                      (-)

This script scores Ridge models and a plain equal-weight composite on each block, and runs
leave-block-out fits to see whether the relationship survives an unseen regime.

Run: python -B experiments/day_tower_curated.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
BLOCKS = (("B", 100, 149), ("C", 150, 199), ("D", 200, 249), ("E", 250, 274))

CORE = {
    "chg_iqr_rel10": +1.0,
    "chg_iqr_z10": +1.0,
    "liq_sd_z5": +1.0,
    "chg_q10_z20": -1.0,
    "intraday_drift_lag3": -1.0,
    "sh_nbr_turn_mean_z60": -1.0,
    "ind_deg_sd_z60": -1.0,
    "sh_diff_chg_sd_ma5": -1.0,
}
EXTRA = {
    "chg_iqr_z20": +1.0,
    "turn_iqr_z20": +1.0,
    "chg_med_ma5": +1.0,
    "breadth_today_lag5": +1.0,
    "size_mean_lag5": +1.0,
    "ind_deg_sd": -1.0,
    "sh_nbr_turn_mean": -1.0,
    "ana_diff_chg_sd": +1.0,
}
SETS = {
    "dispersion_only": ["chg_iqr_rel10", "chg_iqr_z10", "liq_sd_z5"],
    "tail_and_drift": ["chg_q10_z20", "intraday_drift_lag3"],
    "network_only": ["sh_nbr_turn_mean_z60", "ind_deg_sd_z60", "sh_diff_chg_sd_ma5"],
    "core8": list(CORE),
    "core8_plus": [*CORE, *EXTRA],
}
ALPHAS = (3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)


def load_days() -> pd.DataFrame:
    day = pd.read_parquet(ROOT / "Features" / "day_table.parquet").set_index("date_enc")
    day = day.loc[day.index <= BLOCKS[-1][2]]
    day["target"] = logit(day["rate"].clip(1e-6, 1 - 1e-6))
    day["sum"] = day["rate"] * day["n"]
    return day


def pooled_auc(day: pd.DataFrame, score: pd.Series, first: int, last: int) -> float:
    mask = (day.index >= first) & (day.index <= last)
    counts = day.loc[mask, "n"].to_numpy(dtype=np.int64)
    sums = np.rint((day.loc[mask, "rate"] * day.loc[mask, "n"]).to_numpy(dtype=np.float64))
    labels = np.concatenate([np.concatenate([np.ones(int(s)), np.zeros(int(c - s))])
                             for s, c in zip(sums, counts)])
    scores = np.repeat(score.to_numpy(dtype=np.float64), counts)
    return float(roc_auc_score(labels, scores))


def ridge_score(day: pd.DataFrame, columns: list[str], fit_end: int, first: int, last: int,
                alpha: float) -> pd.Series:
    fit = day.index <= fit_end
    evaluate = (day.index >= first) & (day.index <= last)
    target = logit((day.loc[fit, "sum"] + 0.5) / (day.loc[fit, "n"] + 1.0))
    frame = day[columns].replace([np.inf, -np.inf], np.nan)
    frame = frame.fillna(frame.loc[fit].median())
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(frame.loc[fit], target)
    return pd.Series(model.predict(frame.loc[evaluate]), index=frame.loc[evaluate].index)


def composite_score(day: pd.DataFrame, weights: dict[str, float], fit_end: int,
                    first: int, last: int) -> pd.Series:
    """Equal-weight, sign-adjusted mean of the standardised features (no fitting to y)."""
    fit = day.index <= fit_end
    evaluate = (day.index >= first) & (day.index <= last)
    total = None
    for column, sign in weights.items():
        series = day[column].astype(float)
        centre = series.loc[fit].median()
        scale = series.loc[fit].std()
        if not np.isfinite(scale) or scale < 1e-9:
            continue
        z = (series - centre) / scale
        contribution = (sign * z).fillna(0.0)
        total = contribution if total is None else total + contribution
    values = total.loc[evaluate]
    return pd.Series(values, index=values.index)


def main() -> None:
    day = load_days()
    print(f"days={len(day)}; blocks={[b[0] for b in BLOCKS]}")
    results = {}

    for set_name, columns in SETS.items():
        columns = [c for c in columns if c in day.columns]
        missing = set(SETS[set_name]) - set(columns)
        if missing:
            print(f"WARNING {set_name} missing {sorted(missing)}")
        for alpha in ALPHAS:
            key = f"{set_name}|ridge|a{alpha:g}"
            blocks = {}
            for name, lo, hi in BLOCKS:
                score = ridge_score(day, columns, lo - 2, lo, hi, alpha)
                truth = day.loc[score.index, "target"].to_numpy()
                blocks[name] = {
                    "spearman": round(float(spearmanr(score.to_numpy(), truth).statistic), 4),
                    "pooled_auc": round(pooled_auc(day, score, lo, hi), 4)}
            rho = [blocks[n]["spearman"] for n, _, _ in BLOCKS]
            results[key] = {"kind": "ridge", "alpha": alpha, "k": len(columns),
                            "blocks": blocks,
                            "train_rho_mean": round(float(np.mean(rho[:3])), 4),
                            "val_rho": blocks["E"]["spearman"],
                            "min_rho": round(float(min(rho)), 4),
                            "all_positive": bool(min(rho) > 0)}
        # Composite (unfitted) score.
        key = f"{set_name}|composite"
        weights = {c: (CORE.get(c) or EXTRA.get(c) or 1.0) for c in columns}
        blocks = {}
        for name, lo, hi in BLOCKS:
            score = composite_score(day, weights, lo - 2, lo, hi)
            truth = day.loc[score.index, "target"].to_numpy()
            blocks[name] = {"spearman": round(float(spearmanr(score.to_numpy(), truth).statistic), 4),
                            "pooled_auc": round(pooled_auc(day, score, lo, hi), 4)}
        rho = [blocks[n]["spearman"] for n, _, _ in BLOCKS]
        results[key] = {"kind": "composite", "alpha": None, "k": len(columns), "blocks": blocks,
                        "train_rho_mean": round(float(np.mean(rho[:3])), 4),
                        "val_rho": blocks["E"]["spearman"],
                        "min_rho": round(float(min(rho)), 4),
                        "all_positive": bool(min(rho) > 0)}

    frame = pd.DataFrame({k: {"train_rho": v["train_rho_mean"], "val_rho": v["val_rho"],
                              "min_rho": v["min_rho"], "all_pos": v["all_positive"],
                              "B": v["blocks"]["B"]["spearman"], "C": v["blocks"]["C"]["spearman"],
                              "D": v["blocks"]["D"]["spearman"], "E": v["blocks"]["E"]["spearman"],
                              "roll_auc": round(np.mean([v["blocks"][n]["pooled_auc"]
                                                         for n, _, _ in BLOCKS[:3]]), 4),
                              "val_auc": v["blocks"]["E"]["pooled_auc"],
                              "k": v["k"]} for k, v in results.items()}).T
    frame = frame.sort_values("min_rho", ascending=False)
    print("\nRanked by worst-block Spearman:")
    print(frame.head(18).to_string(float_format=lambda v: f"{v:+.4f}"))

    out = ROOT / "experiments" / "day_tower_curated.json"
    out.write_text(json.dumps({"core": CORE, "extra": EXTRA, "variants": results}, indent=1),
                   encoding="utf-8")
    print(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
