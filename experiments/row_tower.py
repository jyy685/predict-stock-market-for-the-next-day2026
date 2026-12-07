"""Row-tower experiment: within-day ranking, and whether the 328 fundamental columns help.

The panel's 342 features are already standardised inside each trading day (per-day mean ~0 and
sd ~1), so a row model can only learn cross-sectional differences. That is exactly what the
daily-AUC diagnostic measures, and it is also where the 328 unused annual-statement columns
could add information: they are raw line items, so economically meaningful ratios can be
rebuilt as differences of z-scores (profit relative to size, leverage, cash quality, ...).

Reported for every feature set on the same rolling folds plus the official validation block:
pooled AUC (the competition metric), mean/worst daily AUC (within-day ranking), log loss.

Run: python -B experiments/row_tower.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from lightgbm import LGBMClassifier, LGBMRanker
from sklearn.metrics import log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
ROLLING_FOLDS = ((100, 149), (150, 199), (200, 249))
OFFICIAL_FOLD = (250, 274)
SEED = 20261207

DAILY = ["feature001", "feature002", "feature003", "feature011", "feature012",
         "feature013", "feature014"]
VALUATION = ["feature007", "feature008", "feature009", "feature010"]
LAGS = [f"up_lag{i}" for i in range(5)]
NET = ["sh_deg", "sh_wsum", "sh_has_nbr", "sh_nbr_chg", "sh_nbr_turn", "sh_nbr_up0",
       "sh_diff_chg", "sh_diff_turn",
       "ind_deg", "ind_wsum", "ind_has_nbr", "ind_nbr_chg", "ind_nbr_turn", "ind_nbr_up0",
       "ind_diff_chg", "ind_diff_turn",
       "ana_deg", "ana_wsum", "ana_has_nbr", "ana_nbr_chg", "ana_nbr_turn", "ana_nbr_up0",
       "ana_diff_chg", "ana_diff_turn"]

# Statement line items (feature ids) used to rebuild ratios as differences of z-scores.
ITEMS = {
    "revenue": "feature015", "cost": "feature033", "op_profit": "feature065",
    "net_income": "feature072", "equity": "feature341", "assets": "feature269",
    "liabilities": "feature323", "cur_assets": "feature229", "cur_liab": "feature307",
    "inventory": "feature222", "receivables": "feature207", "cash": "feature195",
    "op_cash": "feature163", "fixed_assets": "feature250", "lt_liab": "feature315",
    "parent_equity": "feature339",
}


def build_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional factors as differences between standardised line items."""
    out = pd.DataFrame(index=df.index)
    z = {name: df[col] for name, col in ITEMS.items()}
    specs = {
        "roa": z["net_income"] - z["assets"],
        "roe": z["net_income"] - z["equity"],
        "gross": z["revenue"] - z["cost"],
        "leverage": z["liabilities"] - z["assets"],
        "current_liq": z["cur_assets"] - z["cur_liab"],
        "cash_quality": z["op_cash"] - z["net_income"],
        "accruals": z["net_income"] - z["op_cash"],
        "asset_turnover": z["revenue"] - z["assets"],
        "inventory_load": z["inventory"] - z["assets"],
        "receivable_load": z["receivables"] - z["assets"],
        "cash_ratio": z["cash"] - z["assets"],
        "fixed_load": z["fixed_assets"] - z["assets"],
        "equity_ratio": z["equity"] - z["assets"],
        "lt_debt": z["lt_liab"] - z["equity"],
        "op_margin": z["op_profit"] - z["revenue"],
        "parent_share": z["parent_equity"] - z["equity"],
    }
    for name, series in specs.items():
        out[name] = series.astype(np.float32)
    return out


def add_row_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in LAGS:
        raw = out[col].to_numpy(dtype=np.int8)
        out[f"missing_{col}"] = (raw < 0).astype(np.float32)
        out[col] = np.where(raw < 0, 0, raw).astype(np.float32)
    out["hl_spread"] = (out["feature002"] - out["feature003"]).astype(np.float32)
    out["oc_body"] = (1.0 - out["feature001"]).astype(np.float32)
    out["chg_x_turn"] = (out["feature013"] * out["feature011"]).astype(np.float32)
    out["up_lag_sum"] = out[[f"up_lag{i}" for i in range(5)]].sum(axis=1).astype(np.float32)
    # Network-relative position: exactly what the day-z-scored data leaves intact.
    for prefix in ("sh", "ind", "ana"):
        out[f"{prefix}_chg_vs_nbr"] = (out["feature013"] - out[f"{prefix}_nbr_chg"]).astype(np.float32)
        out[f"{prefix}_turn_vs_nbr"] = (out["feature011"] - out[f"{prefix}_nbr_turn"]).astype(np.float32)
    out["nbr_chg_spread"] = (out["ana_nbr_chg"] - out["ind_nbr_chg"]).astype(np.float32)
    return out


def make_model(kind: str, n_estimators: int = 200):
    common = dict(learning_rate=0.03, num_leaves=31, max_depth=6, min_child_samples=500,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=20.0,
                  n_jobs=-1, random_state=SEED, verbosity=-1, deterministic=True,
                  force_col_wise=True)
    if kind == "binary":
        return LGBMClassifier(n_estimators=n_estimators, **common)
    if kind == "ranker":
        return LGBMRanker(objective="lambdarank", n_estimators=n_estimators, **common)
    raise ValueError(kind)


def measure(df: pd.DataFrame, scores: np.ndarray) -> dict[str, float]:
    y = df["label"].to_numpy()
    daily = []
    for _, idx in df.groupby("date_enc", sort=True).indices.items():
        if len(np.unique(y[idx])) == 2:
            daily.append(float(roc_auc_score(y[idx], scores[idx])))
    return {"pooled_auc": float(roc_auc_score(y, scores)),
            "daily_auc": float(np.mean(daily)),
            "worst_daily_auc": float(np.min(daily)),
            "log_loss": float(log_loss(y, np.clip(scores, 1e-7, 1 - 1e-7)))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "experiments" / "row_tower_auc.json")
    args = parser.parse_args()

    panel_cols = ["date_enc", "Stk_enc", *DAILY, *VALUATION, *LAGS]
    frames = {}
    for split in ("Train", "Validation"):
        df = pq.read_table(ROOT / f"{split}.parquet", columns=panel_cols + ["label"]).to_pandas()
        item_cols = list(ITEMS.values())
        extra = pq.read_table(ROOT / f"{split}.parquet", columns=item_cols).to_pandas()
        df = pd.concat([df, extra], axis=1)
        net = pq.read_table(ROOT / "Features" / "network_features.parquet",
                            columns=["date_enc", "Stk_enc", *NET]).to_pandas()
        df = df.merge(net, on=["date_enc", "Stk_enc"], how="left", validate="one_to_one")
        frames[split] = add_row_features(df)
        frames[split] = pd.concat([frames[split], build_ratios(frames[split])], axis=1)
        frames[split] = frames[split].sort_values(["date_enc", "Stk_enc"]).reset_index(drop=True)
        print(f"{split}: {frames[split].shape}", flush=True)

    train, val = frames["Train"], frames["Validation"]
    engineered = ["hl_spread", "oc_body", "chg_x_turn", "up_lag_sum"]
    missing = [f"missing_up_lag{i}" for i in range(5)]
    relative = [f"{p}_{s}" for p in ("sh", "ind", "ana") for s in ("chg_vs_nbr", "turn_vs_nbr")]
    ratios = list(build_ratios(train).columns)

    feature_sets = {
        "daily": [*DAILY, *LAGS, *missing, *engineered],
        "daily_net": [*DAILY, *LAGS, *missing, *engineered, *NET, *relative],
        "daily_net_ratios": [*DAILY, *LAGS, *missing, *engineered, *NET, *relative,
                             *VALUATION, *ratios],
        "daily_ratios": [*DAILY, *LAGS, *missing, *engineered, *VALUATION, *ratios],
    }

    results = {}
    for name, cols in feature_sets.items():
        for kind in ("binary", "ranker"):
            key = f"{name}|{kind}"
            periods = {}
            for first, last in (*ROLLING_FOLDS, OFFICIAL_FOLD):
                official = first == OFFICIAL_FOLD[0]
                period = "official" if official else f"{first}-{last}"
                fit = train["date_enc"] <= first - 2
                evaluate = val if official else train.loc[train["date_enc"].between(first, last)]
                model = make_model(kind)
                x_fit = train.loc[fit, cols]
                y_fit = train.loc[fit, "label"]
                if kind == "ranker":
                    model.fit(x_fit, y_fit, group=train.loc[fit].groupby("date_enc").size().to_numpy())
                    scores = model.predict(evaluate[cols])
                else:
                    model.fit(x_fit, y_fit)
                    scores = model.predict_proba(evaluate[cols])[:, 1]
                periods[period] = measure(evaluate, scores)
                print(f"{key:34s} {period:>8s} pooled={periods[period]['pooled_auc']:.5f} "
                      f"daily={periods[period]['daily_auc']:.5f}", flush=True)
            rolling = [periods[f"{a}-{b}"] for a, b in ROLLING_FOLDS]
            results[key] = {
                "n_features": len(cols),
                "rolling_pooled": float(np.mean([p["pooled_auc"] for p in rolling])),
                "rolling_daily": float(np.mean([p["daily_auc"] for p in rolling])),
                "rolling_worst_daily": float(np.min([p["worst_daily_auc"] for p in rolling])),
                "official_pooled": periods["official"]["pooled_auc"],
                "official_daily": periods["official"]["daily_auc"],
                "periods": periods}
            print(f"{key:34s} rolling pooled={results[key]['rolling_pooled']:.5f} "
                  f"daily={results[key]['rolling_daily']:.5f} | official pooled="
                  f"{results[key]['official_pooled']:.5f} daily={results[key]['official_daily']:.5f}",
                  flush=True)

    args.out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    frame = pd.DataFrame({k: {"k": v["n_features"], "roll_pool": v["rolling_pooled"],
                              "roll_daily": v["rolling_daily"],
                              "roll_worst_daily": v["rolling_worst_daily"],
                              "val_pool": v["official_pooled"],
                              "val_daily": v["official_daily"]} for k, v in results.items()}).T
    frame = frame.sort_values("roll_daily", ascending=False)
    print("\n" + frame.to_string(float_format=lambda v: f"{v:.5f}"))
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
