"""Tower 1 experiment: how well can same-day observables order next-day market breadth?

The Kaggle metric is a pooled ROC-AUC over rows. With ~3,180 stocks per day and 25-30
evaluation days, roughly 96% of scored pairs compare rows from *different* days, so the
pooled metric is dominated by the day-level "water level" (each day's up-rate). This script
isolates that component: every feature is a same-day (day t) cross-sectional statistic and
the target is logit of the day's up-rate, which is the ordering the pooled metric rewards.

Run: python -B experiments/day_tower.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import logit
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
ROLLING_FOLDS = ((100, 149), (150, 199), (200, 249))
OFFICIAL_FOLD = (250, 274)

PANEL_COLS = ["date_enc", "Stk_enc", "feature001", "feature002", "feature003",
              "feature007", "feature008", "feature009", "feature010",
              "feature011", "feature012", "feature013", "feature014",
              "up_lag0", "up_lag1", "up_lag2", "up_lag3", "up_lag4"]
NET_COLS = ["date_enc", "Stk_enc", "sh_deg", "sh_wsum", "ind_deg", "ind_wsum",
            "ana_deg", "ana_wsum", "sh_nbr_chg", "ind_nbr_chg", "ana_nbr_chg",
            "sh_diff_chg", "ind_diff_chg", "ana_diff_chg", "sh_nbr_turn",
            "ind_nbr_turn", "ana_nbr_turn"]


def load_split(split: str, net: pd.DataFrame) -> pd.DataFrame:
    cols = PANEL_COLS + ([] if split == "Test" else ["label"])
    df = pq.read_table(ROOT / f"{split}.parquet", columns=cols).to_pandas()
    df = df.merge(net, on=["date_enc", "Stk_enc"], how="left", validate="one_to_one")
    return df


def build_day_table(df: pd.DataFrame, labeled: bool) -> pd.DataFrame:
    """One row per date_enc, every column a same-day observable cross-sectional summary."""
    g = df.groupby("date_enc", sort=True)
    out = pd.DataFrame(index=np.sort(df["date_enc"].unique()))
    out.index.name = "date_enc"
    if labeled:
        out["n"] = g.size()
        out["rate"] = g["label"].mean()

    chg = df["feature013"]
    turn = df["feature011"]
    liq = df["feature014"]
    size = df["feature012"]

    stats = {
        "chg": chg, "turn": turn, "liq": liq, "size": size,
        "open_ratio": df["feature001"], "high_ratio": df["feature002"],
        "low_ratio": df["feature003"],
    }
    for name, series in stats.items():
        gg = series.groupby(df["date_enc"], sort=True)
        out[f"{name}_mean"] = gg.mean()
        out[f"{name}_sd"] = gg.std()
        out[f"{name}_med"] = gg.median()
    for name in ("chg", "turn"):
        gg = stats[name].groupby(df["date_enc"], sort=True)
        out[f"{name}_q10"] = gg.quantile(0.10)
        out[f"{name}_q90"] = gg.quantile(0.90)
        out[f"{name}_skew"] = gg.skew()
        out[f"{name}_iqr"] = gg.quantile(0.75) - gg.quantile(0.25)

    # Today's realized breadth from today's return, and the last five label breadths.
    today_up = (chg > 0).astype(np.float32)
    out["breadth_today"] = today_up.groupby(df["date_enc"], sort=True).mean()
    for k in range(5):
        col = f"up_lag{k}"
        out[f"breadth_prev{k}"] = (df[col] == 1).groupby(df["date_enc"]).mean()
    # Tails: share of strong movers.
    for thresh in (0.02, 0.05, 0.09):
        out[f"up_big{int(thresh*100)}"] = (chg > thresh).groupby(df["date_enc"]).mean()
        out[f"dn_big{int(thresh*100)}"] = (chg < -thresh).groupby(df["date_enc"]).mean()

    # Intraday shape: mean of (close-open)/close, high/low relative to close.
    out["intraday_drift"] = (1.0 / df["feature001"] - 1.0).groupby(df["date_enc"]).mean()
    out["hl_spread_mean"] = (df["feature002"] - df["feature003"]).groupby(df["date_enc"]).mean()

    # Size-weighted vs equal-weighted return: large-cap leadership measure.
    w = pd.Series(size.to_numpy(dtype=np.float64), index=df.index)
    chg_s = pd.Series(chg.to_numpy(dtype=np.float64), index=df.index)
    out["chg_wmean"] = (chg_s * w).groupby(df["date_enc"]).sum() / w.groupby(df["date_enc"]).sum()
    out["chg_mean_minus_wmean"] = out["chg_mean"] - out["chg_wmean"]

    # Valuation levels (same-day), useful as slow regime variables.
    for col in ("feature007", "feature008", "feature009", "feature010"):
        out[f"{col}_med"] = df[col].groupby(df["date_enc"]).median()

    # Network macro: centrality spread, neighbourhood return, and cross-network disagreement.
    for col in ("sh_deg", "ind_deg", "ana_deg", "sh_wsum", "ind_wsum", "ana_wsum"):
        gg = df[col].groupby(df["date_enc"])
        out[f"{col}_mean"] = gg.mean()
        out[f"{col}_sd"] = gg.std()
    for col in ("sh_nbr_chg", "ind_nbr_chg", "ana_nbr_chg"):
        gg = df[col].groupby(df["date_enc"])
        out[f"{col}_mean"] = gg.mean()
        out[f"{col}_sd"] = gg.std()
        out[f"{col}_mean_minus_chg"] = out[f"{col}_mean"] - out["chg_mean"]
    for col in ("sh_diff_chg", "ind_diff_chg", "ana_diff_chg"):
        out[f"{col}_mean"] = df[col].groupby(df["date_enc"]).mean()
        out[f"{col}_sd"] = df[col].groupby(df["date_enc"]).std()
    out["net_disagree"] = out["ana_nbr_chg_mean"] - out["ind_nbr_chg_mean"]
    for col in ("sh_nbr_turn", "ind_nbr_turn", "ana_nbr_turn"):
        out[f"{col}_mean"] = df[col].groupby(df["date_enc"]).mean()

    # Network resonance: cross-sectional correlation of own return with neighbourhood return.
    for prefix in ("sh", "ind", "ana"):
        a = df["feature013"].to_numpy(dtype=np.float64)
        b = df[f"{prefix}_nbr_chg"].to_numpy(dtype=np.float64)
        frame = pd.DataFrame({"d": df["date_enc"].to_numpy(), "a": a, "b": b})
        frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
        def corr(x: pd.DataFrame) -> float:
            if len(x) < 30 or x["a"].std() == 0 or x["b"].std() == 0:
                return np.nan
            return float(np.corrcoef(x["a"], x["b"])[0, 1])
        out[f"{prefix}_resonance"] = frame.groupby("d").apply(corr, include_groups=False)
    return out


def add_history(day: pd.DataFrame) -> pd.DataFrame:
    """Lagged day features: everything at t-1, t-2, ... is known by day t close."""
    base = ["chg_mean", "chg_sd", "chg_med", "chg_iqr", "chg_skew", "chg_q10", "chg_q90",
            "breadth_today", "turn_mean", "turn_sd", "size_mean", "liq_mean",
            "high_ratio_mean", "low_ratio_mean", "chg_wmean",
            "sh_nbr_chg_mean", "ind_nbr_chg_mean", "ana_nbr_chg_mean",
            "sh_resonance", "ind_resonance", "ana_resonance"]
    out = day.copy()
    for col in base:
        if col not in out:
            continue
        for lag in (1, 2, 3, 5):
            out[f"{col}_lag{lag}"] = out[col].shift(lag)
    for span in (5, 10, 20):
        out[f"chg_mean_ma{span}"] = out["chg_mean"].rolling(span).mean()
        out[f"chg_sd_ma{span}"] = out["chg_sd"].rolling(span).mean()
        out[f"breadth_ma{span}"] = out["breadth_today"].rolling(span).mean()
        out[f"turn_mean_ma{span}"] = out["turn_mean"].rolling(span).mean()
    out["breadth_change"] = out["breadth_today"] - out["breadth_today_lag1"]
    out["breadth_change3"] = out["breadth_today"] - out["breadth_today_lag3"]
    out["chg_momentum"] = out["chg_mean"] - out["chg_mean_ma5"]
    out["vol_ratio"] = out["chg_sd"] / out["chg_sd_ma20"]
    out["turn_ratio"] = out["turn_mean"] / out["turn_mean_ma20"]
    out["chg_z20"] = (out["chg_mean"] - out["chg_mean_ma20"]) / out["chg_sd_ma20"].replace(0, np.nan)
    out["breadth_z20"] = out["breadth_today"] - out["breadth_ma20"]
    return out


def row_auc(label: np.ndarray, day_score: pd.Series, dates: np.ndarray) -> float:
    scores = day_score.reindex(dates).to_numpy(dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("non-finite day score")
    return float(roc_auc_score(label, scores))


def evaluate_variant(day: pd.DataFrame, valid: pd.DataFrame, first: int, last: int) -> dict:
    """Fit a Ridge on days <= first-2, score days first..last, return pooled row-level AUC."""
    fit_mask = day.index <= first - 2
    eval_mask = (day.index >= first) & (day.index <= last)
    target = logit((day.loc[fit_mask, "sum"] + 0.5) / (day.loc[fit_mask, "n"] + 1.0))
    y = valid["label"].to_numpy()
    dates = valid["date_enc"].to_numpy()
    result = {}
    for name, cols in VARIANTS.items():
        cols = [c for c in cols if c in day.columns]
        frame = day[cols].replace([np.inf, -np.inf], np.nan)
        frame = frame.fillna(frame.loc[fit_mask].median())
        model = make_pipeline(StandardScaler(), Ridge(alpha=ALPHA)).fit(frame.loc[fit_mask], target)
        score = pd.Series(model.predict(frame.loc[eval_mask]), index=frame.loc[eval_mask].index)
        result[name] = {"pooled_auc": row_auc(y, score, dates),
                        "n_features": len(cols),
                        "coef": dict(zip(cols, np.round(model[-1].coef_, 4).tolist()))}
    return result


ALPHA = 10.0
VARIANTS = {
    "chg_only": ["chg_mean"],
    "breadth_only": ["breadth_today"],
    "prev_breadth_only": ["breadth_prev0"],
    "chg_and_breadth": ["chg_mean", "breadth_today"],
    "core6": ["chg_mean", "breadth_today", "chg_sd", "chg_iqr", "turn_sd", "turn_mean"],
    "core6_lag": ["chg_mean", "breadth_today", "chg_sd", "chg_iqr", "turn_sd", "turn_mean",
                  "chg_mean_lag1", "breadth_today_lag1"],
    "reversion": ["chg_mean", "breadth_today", "breadth_change", "chg_z20", "breadth_prev0",
                  "breadth_prev1", "breadth_prev2"],
    "wide": ["chg_mean", "chg_sd", "chg_med", "chg_iqr", "chg_skew", "chg_q10", "chg_q90",
             "breadth_today", "turn_mean", "turn_sd", "size_mean", "liq_mean",
             "high_ratio_mean", "low_ratio_mean", "chg_wmean", "chg_mean_minus_wmean",
             "breadth_change", "chg_z20", "vol_ratio", "turn_ratio"],
    "wide_net": ["chg_mean", "chg_sd", "chg_med", "chg_iqr", "chg_skew", "chg_q10", "chg_q90",
                 "breadth_today", "turn_mean", "turn_sd", "size_mean", "liq_mean",
                 "high_ratio_mean", "low_ratio_mean", "chg_wmean", "chg_mean_minus_wmean",
                 "breadth_change", "chg_z20", "vol_ratio", "turn_ratio",
                 "sh_nbr_chg_mean", "ind_nbr_chg_mean", "ana_nbr_chg_mean",
                 "sh_resonance", "ind_resonance", "ana_resonance", "net_disagree",
                 "sh_deg_mean", "ana_wsum_mean"],
    "wide_net_lag": ["chg_mean", "chg_sd", "chg_med", "chg_iqr", "chg_skew", "chg_q10", "chg_q90",
                     "breadth_today", "turn_mean", "turn_sd", "size_mean", "liq_mean",
                     "high_ratio_mean", "low_ratio_mean", "chg_wmean", "chg_mean_minus_wmean",
                     "breadth_change", "chg_z20", "vol_ratio", "turn_ratio",
                     "sh_nbr_chg_mean", "ind_nbr_chg_mean", "ana_nbr_chg_mean",
                     "sh_resonance", "ind_resonance", "ana_resonance", "net_disagree",
                     "sh_deg_mean", "ana_wsum_mean",
                     "chg_mean_lag1", "breadth_today_lag1", "chg_mean_lag2",
                     "breadth_today_lag2", "chg_mean_ma5", "breadth_ma5", "chg_sd_ma20"],
}


def main() -> None:
    net = pq.read_table(ROOT / "Features" / "network_features.parquet", columns=NET_COLS).to_pandas()
    train = load_split("Train", net)
    val = load_split("Validation", net)
    del net

    train_day = build_day_table(train, labeled=True)
    train_day["sum"] = train_day["rate"] * train_day["n"]
    val_day = build_day_table(val, labeled=True)
    val_day["sum"] = val_day["rate"] * val_day["n"]

    train_hist = add_history(train_day)
    # History needs pre-fold context, so compute the combined table and then restrict.
    full_day = add_history(pd.concat([train_day, val_day]))
    train_hist = full_day.loc[full_day.index <= 249]
    eval_days = full_day.loc[full_day.index >= 250]

    print(f"train days={len(train_day)} val days={len(val_day)} features={full_day.shape[1]}")

    periods = {}
    for first, last in (*ROLLING_FOLDS, OFFICIAL_FOLD):
        official = first == OFFICIAL_FOLD[0]
        period = "official" if official else f"{first}-{last}"
        if official:
            day_frame, row_frame = full_day, val
        else:
            day_frame, row_frame = train_hist, train.loc[train["date_enc"].between(first, last)]
        res = evaluate_variant(day_frame, row_frame, first, last)
        periods[period] = res
        print(f"\n{period}")
        for name, info in sorted(res.items(), key=lambda kv: -kv[1]["pooled_auc"]):
            print(f"  {name:22s} pooled={info['pooled_auc']:.6f} k={info['n_features']}")

    rolling = {name: float(np.mean([periods[f"{a}-{b}"][name]["pooled_auc"] for a, b in ROLLING_FOLDS]))
               for name in VARIANTS}
    print("\nRolling mean pooled AUC:")
    for name, value in sorted(rolling.items(), key=lambda kv: -kv[1]):
        print(f"  {name:22s} {value:.6f}  official={periods['official'][name]['pooled_auc']:.6f}")

    payload = {"periods": periods,
               "rolling_mean_pooled_auc": {k: round(v, 6) for k, v in rolling.items()},
               "ridge_alpha": ALPHA,
               "note": "Day scores broadcast to rows; AUC equals the pooled metric of a pure water-level model."}
    out = ROOT / "experiments" / "day_tower_auc.json"
    out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
