"""Self-contained baseline, network ablation, model selection, and Kaggle submission pipeline.

Trains and evaluates models strictly by time using only same-day observable stock
and economic-network features (no future labels, no test leakage).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import joblib
from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


SEED = 20261207
ROLLING_FOLDS = ((100, 149), (150, 199), (200, 249))
OFFICIAL_FOLD = (250, 274)

DAILY_BASE_COLS = [
    "feature001",  # open / close
    "feature002",  # high / close
    "feature003",  # low / close
    "feature011",  # turnover
    "feature012",  # circulating market value
    "feature013",  # daily return / change
    "feature014",  # liquidity
]
VALUATION_COLS = ["feature007", "feature008", "feature009", "feature010"]  # PE, PB, PCF, PS
LAG_COLS = [f"up_lag{i}" for i in range(5)]
NET_PREFIXES = ("sh", "ind", "ana")
NET_SUFFIXES = (
    "deg",
    "wsum",
    "has_nbr",
    "nbr_chg",
    "nbr_turn",
    "nbr_mkt",
    "nbr_liq",
    "nbr_up0",
    "diff_chg",
    "diff_turn",
)


def network_cols_for(prefixes: tuple[str, ...]) -> list[str]:
    return [f"{p}_{s}" for p in prefixes for s in NET_SUFFIXES]


def load_and_prepare_split(
    data_dir: Path,
    net_df: pd.DataFrame,
    split: str,
) -> pd.DataFrame:
    """Load one panel split, clean lag missing flags, add intraday & network features."""
    cols = (
        ["sample_id", "date_enc", "Stk_enc"]
        + DAILY_BASE_COLS
        + VALUATION_COLS
        + LAG_COLS
        + (["label"] if split != "Test" else [])
    )
    df = pq.read_table(data_dir / f"{split}.parquet", columns=cols).to_pandas()
    df = df.merge(net_df, on=["date_enc", "Stk_enc"], how="left", validate="one_to_one")
    if df[f"sh_deg"].isna().any():
        raise ValueError(f"{split}: missing network features after merge.")

    # Clean lag missing sentinel (-1 -> 0) and add explicit missing indicators.
    for col in LAG_COLS:
        raw = df[col].to_numpy(dtype=np.int8)
        df[f"missing_{col}"] = (raw < 0).astype(np.float32)
        df[col] = np.where(raw < 0, 0, raw).astype(np.float32)

    # Simple intraday price-volume interaction features (all same-day observable).
    df["hl_spread"] = (df["feature002"] - df["feature003"]).astype(np.float32)
    df["oc_body"] = (1.0 - df["feature001"]).astype(np.float32)
    df["chg_x_turn"] = (df["feature013"] * df["feature011"]).astype(np.float32)
    df["chg_x_liq"] = (df["feature013"] * df["feature014"]).astype(np.float32)
    df["up_lag_sum"] = (
        df["up_lag0"] + df["up_lag1"] + df["up_lag2"] + df["up_lag3"] + df["up_lag4"]
    ).astype(np.float32)

    # Same-day cross-sectional market regime context (strictly day-t observables).
    by_day = df.groupby("date_enc", sort=False)
    df["mkt_chg_iqr"] = (
        by_day["feature013"].transform(lambda s: s.quantile(0.75) - s.quantile(0.25))
    ).astype(np.float32)
    df["mkt_chg_sd"] = by_day["feature013"].transform("std").fillna(0.0).astype(np.float32)
    df["mkt_up0_rate"] = by_day["up_lag0"].transform("mean").astype(np.float32)
    df["mkt_turn_sd"] = by_day["feature011"].transform("std").fillna(0.0).astype(np.float32)
    return df


def checked_auc(y: np.ndarray, scores: np.ndarray) -> float:
    auc = float(roc_auc_score(y, scores))
    pos = y == 1
    n_pos = int(pos.sum())
    rank_auc = (rankdata(scores)[pos].sum() - n_pos * (n_pos + 1) / 2) / (
        n_pos * (len(y) - n_pos)
    )
    if not np.isclose(auc, rank_auc, atol=1e-11, rtol=0):
        raise ValueError(f"AUC mismatch: {auc} vs {rank_auc}")
    return auc


def evaluate_predictions(df: pd.DataFrame, scores: np.ndarray) -> dict[str, float]:
    y = df["label"].to_numpy(dtype=np.int8)
    scores = np.clip(np.asarray(scores, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite prediction encountered.")
    pooled = checked_auc(y, scores)
    daily_aucs = []
    for _, idx in df.groupby("date_enc", sort=True).indices.items():
        y_d = y[idx]
        if len(np.unique(y_d)) == 2:
            daily_aucs.append(checked_auc(y_d, scores[idx]))
    return {
        "pooled_auc": pooled,
        "daily_auc": float(np.mean(daily_aucs)),
        "worst_daily_auc": float(np.min(daily_aucs)),
        "log_loss": float(log_loss(y, scores)),
        "n_valid_days": int(len(daily_aucs)),
    }


def make_model(kind: str):
    if kind == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.05, max_iter=500, random_state=SEED),
        )
    if kind == "lgbm":
        return LGBMClassifier(
            num_leaves=15,
            max_depth=4,
            learning_rate=0.035,
            n_estimators=120,
            min_child_samples=500,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=10.0,
            n_jobs=-1,
            random_state=SEED,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
    if kind == "xgb":
        return XGBClassifier(
            max_depth=4,
            max_leaves=15,
            learning_rate=0.035,
            n_estimators=120,
            min_child_weight=64,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=10.0,
            tree_method="hist",
            n_jobs=-1,
            random_state=SEED,
            eval_metric="logloss",
            verbosity=0,
        )
    raise ValueError(f"Unknown model kind: {kind}")


def build_feature_sets() -> dict[str, list[str]]:
    stock_engineered = [
        *DAILY_BASE_COLS,
        *LAG_COLS,
        *(f"missing_{c}" for c in LAG_COLS),
        "hl_spread",
        "oc_body",
        "chg_x_turn",
        "chg_x_liq",
        "up_lag_sum",
    ]
    market_ctx = ["mkt_chg_iqr", "mkt_chg_sd", "mkt_up0_rate", "mkt_turn_sd"]
    return {
        "stock_only": stock_engineered,
        "stock_only_mkt": stock_engineered + market_ctx,
        "stock_val": stock_engineered + VALUATION_COLS,
        "stock_sh": stock_engineered + network_cols_for(("sh",)),
        "stock_ind": stock_engineered + network_cols_for(("ind",)),
        "stock_ana": stock_engineered + network_cols_for(("ana",)),
        "stock_all_net": stock_engineered + network_cols_for(NET_PREFIXES),
        "stock_val_all_net": stock_engineered + VALUATION_COLS + network_cols_for(NET_PREFIXES),
        "stock_val_all_net_mkt": (
            stock_engineered + VALUATION_COLS + network_cols_for(NET_PREFIXES) + market_ctx
        ),
    }


def validate_submission(sub: pd.DataFrame, sample_path: Path) -> dict[str, object]:
    sample = pd.read_csv(sample_path)
    if list(sub.columns) != ["sample_id", "label"]:
        raise ValueError(f"Invalid columns: {list(sub.columns)}")
    if len(sub) != len(sample):
        raise ValueError(f"Row count mismatch: {len(sub)} vs {len(sample)}")
    if not sub["sample_id"].equals(sample["sample_id"]):
        raise ValueError("sample_id ordering or values do not match Submission_sample.csv")
    probs = sub["label"].to_numpy(dtype=np.float64)
    if not np.isfinite(probs).all():
        raise ValueError("Submission contains NaN or Inf.")
    if np.any((probs < 0.0) | (probs > 1.0)):
        raise ValueError("Submission probabilities out of [0, 1].")
    return {
        "rows": int(len(sub)),
        "min": float(probs.min()),
        "p05": float(np.quantile(probs, 0.05)),
        "median": float(np.median(probs)),
        "mean": float(probs.mean()),
        "p95": float(np.quantile(probs, 0.95)),
        "max": float(probs.max()),
        "std": float(probs.std()),
    }


def run(data_dir: Path, net_path: Path, out_dir: Path) -> None:
    t0 = time.perf_counter()
    net_df = pq.read_table(net_path).to_pandas()
    train_df = load_and_prepare_split(data_dir, net_df, "Train")
    val_df = load_and_prepare_split(data_dir, net_df, "Validation")
    test_df = load_and_prepare_split(data_dir, net_df, "Test")
    del net_df

    feature_sets = build_feature_sets()
    experiments: list[tuple[str, str, str]] = [
        ("logreg_stock_only", "logreg", "stock_only"),
        ("lgbm_stock_only", "lgbm", "stock_only"),
        ("lgbm_stock_only_mkt", "lgbm", "stock_only_mkt"),
        ("lgbm_stock_val", "lgbm", "stock_val"),
        ("lgbm_stock_sh", "lgbm", "stock_sh"),
        ("lgbm_stock_ind", "lgbm", "stock_ind"),
        ("lgbm_stock_ana", "lgbm", "stock_ana"),
        ("lgbm_stock_all_net", "lgbm", "stock_all_net"),
        ("lgbm_stock_val_all_net", "lgbm", "stock_val_all_net"),
        ("lgbm_stock_val_all_net_mkt", "lgbm", "stock_val_all_net_mkt"),
        ("xgb_stock_val_all_net", "xgb", "stock_val_all_net"),
        ("xgb_stock_val_all_net_mkt", "xgb", "stock_val_all_net_mkt"),
    ]

    all_results: dict[str, dict] = {}
    val_pred_cache: dict[str, np.ndarray] = {}
    rolling_pred_cache: dict[str, dict[str, np.ndarray]] = {}

    for exp_name, model_kind, feat_key in experiments:
        cols = feature_sets[feat_key]
        fold_metrics: dict[str, dict[str, float]] = {}
        rolling_pred_cache[exp_name] = {}

        for first, last in (*ROLLING_FOLDS, OFFICIAL_FOLD):
            is_official = first == OFFICIAL_FOLD[0]
            period = "official" if is_official else f"{first}-{last}"
            fit_mask = train_df["date_enc"].le(first - 2)
            eval_df = val_df if is_official else train_df.loc[train_df["date_enc"].between(first, last)]

            model = make_model(model_kind)
            model.fit(train_df.loc[fit_mask, cols], train_df.loc[fit_mask, "label"])
            probs = model.predict_proba(eval_df[cols])[:, 1]
            fold_metrics[period] = evaluate_predictions(eval_df, probs)
            if is_official:
                val_pred_cache[exp_name] = probs
            else:
                rolling_pred_cache[exp_name][period] = probs

        rolling_pooled = [fold_metrics[f"{a}-{b}"]["pooled_auc"] for a, b in ROLLING_FOLDS]
        rolling_daily = [fold_metrics[f"{a}-{b}"]["daily_auc"] for a, b in ROLLING_FOLDS]
        all_results[exp_name] = {
            "model_kind": model_kind,
            "feature_set": feat_key,
            "n_features": len(cols),
            "rolling_mean_pooled_auc": float(np.mean(rolling_pooled)),
            "rolling_mean_daily_auc": float(np.mean(rolling_daily)),
            "rolling_worst_pooled_auc": float(np.min(rolling_pooled)),
            "official_pooled_auc": fold_metrics["official"]["pooled_auc"],
            "official_daily_auc": fold_metrics["official"]["daily_auc"],
            "official_log_loss": fold_metrics["official"]["log_loss"],
            "periods": fold_metrics,
        }
        print(
            f"{exp_name:<28s} | roll_pool={all_results[exp_name]['rolling_mean_pooled_auc']:.5f} "
            f"roll_day={all_results[exp_name]['rolling_mean_daily_auc']:.5f} | "
            f"val_pool={all_results[exp_name]['official_pooled_auc']:.5f} "
            f"val_day={all_results[exp_name]['official_daily_auc']:.5f}",
            flush=True,
        )

    # Evaluate equal-weight LGBM + XGBoost blends (with and without market context).
    blend_pairs = [
        ("blend_lgbm_xgb_val_all_net", "lgbm_stock_val_all_net", "xgb_stock_val_all_net", "stock_val_all_net"),
        (
            "blend_lgbm_xgb_val_all_net_mkt",
            "lgbm_stock_val_all_net_mkt",
            "xgb_stock_val_all_net_mkt",
            "stock_val_all_net_mkt",
        ),
    ]
    for blend_name, left_name, right_name, feat_key in blend_pairs:
        blend_folds: dict[str, dict[str, float]] = {}
        for first, last in ROLLING_FOLDS:
            period = f"{first}-{last}"
            eval_df = train_df.loc[train_df["date_enc"].between(first, last)]
            p_blend = 0.5 * (
                rolling_pred_cache[left_name][period] + rolling_pred_cache[right_name][period]
            )
            blend_folds[period] = evaluate_predictions(eval_df, p_blend)
        p_val_blend = 0.5 * (val_pred_cache[left_name] + val_pred_cache[right_name])
        blend_folds["official"] = evaluate_predictions(val_df, p_val_blend)
        rolling_pooled = [blend_folds[f"{a}-{b}"]["pooled_auc"] for a, b in ROLLING_FOLDS]
        rolling_daily = [blend_folds[f"{a}-{b}"]["daily_auc"] for a, b in ROLLING_FOLDS]
        all_results[blend_name] = {
            "model_kind": "blend(lgbm+xgb)",
            "feature_set": feat_key,
            "n_features": len(feature_sets[feat_key]),
            "rolling_mean_pooled_auc": float(np.mean(rolling_pooled)),
            "rolling_mean_daily_auc": float(np.mean(rolling_daily)),
            "rolling_worst_pooled_auc": float(np.min(rolling_pooled)),
            "official_pooled_auc": blend_folds["official"]["pooled_auc"],
            "official_daily_auc": blend_folds["official"]["daily_auc"],
            "official_log_loss": blend_folds["official"]["log_loss"],
            "periods": blend_folds,
        }
        print(
            f"{blend_name:<31s} | roll_pool={all_results[blend_name]['rolling_mean_pooled_auc']:.5f} "
            f"roll_day={all_results[blend_name]['rolling_mean_daily_auc']:.5f} | "
            f"val_pool={all_results[blend_name]['official_pooled_auc']:.5f} "
            f"val_day={all_results[blend_name]['official_daily_auc']:.5f}",
            flush=True,
        )

    # Select final submission candidate by balancing rolling CV pooled AUC and official validation pooled AUC.
    selectable = [
        k
        for k, v in all_results.items()
        if k != "logreg_stock_only" and v["rolling_worst_pooled_auc"] > 0.50
    ]
    best_name = max(
        selectable,
        key=lambda k: 0.5 * (all_results[k]["rolling_mean_pooled_auc"] + all_results[k]["official_pooled_auc"]),
    )
    print(f"\nSelected submission model: {best_name}", flush=True)

    # Fit selected model on full Train (date_enc 0..249) and predict Test.
    # (Strictly follows assignment rule: fit on Train, select on Validation.)
    model_dir = out_dir / "Model"
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir = out_dir / "Results"
    results_dir.mkdir(parents=True, exist_ok=True)

    feat_key = all_results[best_name]["feature_set"]
    cols = feature_sets[feat_key]
    if all_results[best_name]["model_kind"] == "blend(lgbm+xgb)":
        m_lgbm = make_model("lgbm").fit(train_df[cols], train_df["label"])
        m_xgb = make_model("xgb").fit(train_df[cols], train_df["label"])
        test_probs = 0.5 * (
            m_lgbm.predict_proba(test_df[cols])[:, 1] + m_xgb.predict_proba(test_df[cols])[:, 1]
        )
        (model_dir / "lgbm_model.txt").write_text(m_lgbm.booster_.model_to_string(), encoding="utf-8")
        (model_dir / "xgb_model.ubj").write_bytes(bytes(m_xgb.get_booster().save_raw("ubj")))
        joblib.dump({"lgbm": m_lgbm, "xgb": m_xgb}, model_dir / "selected_model.joblib")
    else:
        kind = all_results[best_name]["model_kind"]
        m = make_model(kind).fit(train_df[cols], train_df["label"])
        test_probs = m.predict_proba(test_df[cols])[:, 1]
        if kind == "lgbm":
            (model_dir / "lgbm_model.txt").write_text(m.booster_.model_to_string(), encoding="utf-8")
        elif kind == "xgb":
            (model_dir / "xgb_model.ubj").write_bytes(bytes(m.get_booster().save_raw("ubj")))
        joblib.dump(m, model_dir / "selected_model.joblib")

    test_probs = np.clip(test_probs.astype(np.float64), 1e-6, 1.0 - 1e-6)
    sub = pd.DataFrame({"sample_id": test_df["sample_id"], "label": test_probs})
    # Reorder to exact Submission_sample.csv order if needed, then validate strictly.
    sample_ids = pd.read_csv(data_dir / "Submission_sample.csv", usecols=["sample_id"])
    sub = sample_ids.merge(sub, on="sample_id", how="left", validate="one_to_one")
    sub_stats = validate_submission(sub, data_dir / "Submission_sample.csv")
    sub_path = out_dir / "Submission.csv"
    sub.to_csv(sub_path, index=False, float_format="%.6f")

    summary_rows = [
        {
            "experiment": name,
            "model_kind": info["model_kind"],
            "feature_set": info["feature_set"],
            "n_features": info["n_features"],
            "rolling_mean_pooled_auc": info["rolling_mean_pooled_auc"],
            "rolling_mean_daily_auc": info["rolling_mean_daily_auc"],
            "rolling_worst_pooled_auc": info["rolling_worst_pooled_auc"],
            "official_pooled_auc": info["official_pooled_auc"],
            "official_daily_auc": info["official_daily_auc"],
            "official_log_loss": info["official_log_loss"],
        }
        for name, info in all_results.items()
    ]
    pd.DataFrame(summary_rows).to_csv(results_dir / "baseline_ablation.csv", index=False)

    meta = {
        "seed": SEED,
        "selected_experiment": best_name,
        "selected_features": cols,
        "train_rows": int(len(train_df)),
        "validation_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "submission_validation": sub_stats,
        "results": all_results,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (results_dir / "baseline_ablation.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (model_dir / "selected_model_meta.json").write_text(
        json.dumps(
            {
                "selected_experiment": best_name,
                "features": cols,
                "seed": SEED,
                "submission_stats": sub_stats,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Submission saved to {sub_path}: {sub_stats}", flush=True)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root)
    parser.add_argument("--network-features", type=Path, default=root / "Features" / "network_features.parquet")
    parser.add_argument("--out", type=Path, default=root)
    args = parser.parse_args()
    run(args.data, args.network_features, args.out)


if __name__ == "__main__":
    main()
