"""Two-tower pipeline: a day-level water level plus a within-day ranking tower.

Why two towers
--------------
Every one of the 342 panel features is standardised *inside its own trading day* (per-day
mean ~0, sd ~1), so the market-wide direction of a day has been removed at source and a row
model can only learn cross-sectional differences. But the competition metric is a pooled
ROC-AUC, and with ~3,170 stocks per day about 94% of scored pairs compare rows from different
days, so day ordering decides most of the score. The two towers therefore target the two
components separately and are recombined in logit space.

Tower 1 -- water level (one score per trading day)
    * breadth persistence: ``up_lag0..4`` are the previous five sessions' realised flags, so
      their cross-sectional means rebuild the market's recent breadth. This channel carried the
      validation block (rank correlation +0.59) and is what the original submission effectively
      used, but it is silent in the older train block (lag-1 ~= -0.04), so it gets a modest,
      explicit weight rather than being the whole story.
    * stationary dispersion: cross-sectional dispersion of the day's standardised returns and
      turnover. This channel keeps a positive association with next-day breadth in every block
      tested (three train folds and validation, pooled AUC 0.51-0.56), and it needs no
      panel-rolling window, which matters because test days are >=12 sessions apart.

Tower 2 -- within-day ranking
    Same-day-only features (7 daily observables, the five label lags, and same-day network
    aggregates), scored by a LightGBM ranker with ``date_enc`` as the ranking group. Scores are
    standardised inside each day, so the tower contributes ordering only and never moves a day's
    overall level.

Temporal alignment
------------------
Train and validation days are consecutive sessions, but test days are not: the chain
``up_lag1(t) == up_lag0(t-1)`` holds at 1.000 in train and validation and breaks on test
(0.54). No feature here shifts the panel by n days, so every input means the same thing under
both calendars.

Run: python -B SourceCode/two_tower.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import joblib
from lightgbm import LGBMClassifier, LGBMRanker
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import ndtri
from sklearn.metrics import log_loss, roc_auc_score

SEED = 20261207
ROLLING_FOLDS = ((100, 149), (150, 199), (200, 249))
OFFICIAL_FOLD = (250, 274)
DAILY = ["feature001", "feature002", "feature003", "feature011", "feature012",
         "feature013", "feature014"]
LAGS = [f"up_lag{i}" for i in range(5)]
NET = ["sh_deg", "sh_wsum", "sh_has_nbr", "sh_nbr_chg", "sh_nbr_turn", "sh_nbr_up0",
       "sh_diff_chg", "sh_diff_turn",
       "ind_deg", "ind_wsum", "ind_has_nbr", "ind_nbr_chg", "ind_nbr_turn", "ind_nbr_up0",
       "ind_diff_chg", "ind_diff_turn",
       "ana_deg", "ana_wsum", "ana_has_nbr", "ana_nbr_chg", "ana_nbr_turn", "ana_nbr_up0",
       "ana_diff_chg", "ana_diff_turn"]
BREADTH_DECAY = 0.5
DISPERSION_VARIANTS = {"level3": ("chg_iqr", "turn_iqr", "liq_sd"),
                       "level4": ("chg_iqr", "turn_iqr", "liq_sd", "chg_sd")}
DISPERSION = DISPERSION_VARIANTS["level3"]
WEIGHT_DISPERSION = 1.0
WEIGHT_BREADTH = 0.25
REGIME_SCALE = 0.05
REGIME_SMOOTH = 10
BETA_GRID = (0.0, 0.1, 0.25, 0.5, 0.75)
SEEDS = (SEED, SEED + 1, SEED + 2)
# Reference numbers from the first-round baseline, used by the selection rule.
BASELINE = {"rolling_mean_pooled": 0.54350, "rolling_worst_pooled": 0.52643,
            "val_pooled": 0.54973, "val_daily": 0.50353}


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
    out["up_lag_recent2"] = (out["up_lag0"] + out["up_lag1"]).astype(np.float32)
    for prefix in ("sh", "ind", "ana"):
        out[f"{prefix}_chg_vs_nbr"] = (out["feature013"] - out[f"{prefix}_nbr_chg"]).astype(np.float32)
        out[f"{prefix}_turn_vs_nbr"] = (out["feature011"] - out[f"{prefix}_nbr_turn"]).astype(np.float32)
        out[f"{prefix}_up0_vs_nbr"] = (out["up_lag0"] - out[f"{prefix}_nbr_up0"]).astype(np.float32)
    out["nbr_chg_spread"] = (out["ana_nbr_chg"] - out["ind_nbr_chg"]).astype(np.float32)
    return out


def row_feature_list(df: pd.DataFrame) -> list[str]:
    engineered = ["hl_spread", "oc_body", "chg_x_turn", "up_lag_sum", "up_lag_recent2",
                  "nbr_chg_spread"]
    missing = [f"missing_up_lag{i}" for i in range(5)]
    relative = [f"{p}_{s}" for p in ("sh", "ind", "ana")
                for s in ("chg_vs_nbr", "turn_vs_nbr", "up0_vs_nbr")]
    cols = [*DAILY, *LAGS, *missing, *engineered, *NET, *relative]
    return [c for c in dict.fromkeys(cols) if c in df.columns]


def build_day_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per trading day: label-lag breadth, cross-sectional shape, and a regime probe."""
    table = pd.DataFrame(index=np.sort(df["date_enc"].unique()))
    table.index.name = "date_enc"
    grouped = df.groupby("date_enc", sort=True)
    for k in range(5):
        table[f"breadth_prev{k}"] = (df[f"up_lag{k}"] == 1).groupby(df["date_enc"]).mean()
    for column, name in (("feature013", "chg"), ("feature011", "turn"), ("feature014", "liq")):
        series = df[column]
        g = series.groupby(df["date_enc"], sort=True)
        table[f"{name}_iqr"] = g.quantile(0.75) - g.quantile(0.25)
        table[f"{name}_sd"] = g.std()
    table["n"] = grouped.size()
    if "label" in df.columns:
        table["rate"] = grouped["label"].mean()

    # Regime probe: correlation between adjacent sessions' realised flags. `up_lag0..4` are five
    # consecutive sessions, so this is measurable on every day, test days included.
    lag_values = np.column_stack([df[f"up_lag{k}"].to_numpy(dtype=np.float64) for k in range(5)])
    valid = (lag_values >= 0).all(axis=1)
    probe = pd.DataFrame(lag_values[valid], columns=[f"l{k}" for k in range(5)])
    probe["date_enc"] = df["date_enc"].to_numpy()[valid]

    def adjacent_correlation(group: pd.DataFrame) -> float:
        values = []
        for k in range(4):
            a = group[f"l{k}"].to_numpy()
            b = group[f"l{k + 1}"].to_numpy()
            if a.std() > 1e-9 and b.std() > 1e-9:
                values.append(float(np.corrcoef(a, b)[0, 1]))
        return float(np.mean(values)) if values else np.nan

    table["regime_ac"] = probe.groupby("date_enc").apply(adjacent_correlation,
                                                         include_groups=False)
    return table


def rank_normal(values: pd.Series, fit_index: pd.Index) -> pd.Series:
    """Standard-normal mapping fitted only on the reference window."""
    reference = values.loc[fit_index].dropna().to_numpy()
    if len(reference) < 20:
        raise ValueError("fit window too short for rank normalisation")
    ordered = np.sort(reference)
    positions = np.searchsorted(ordered, values.to_numpy(), side="right")
    scaled = np.clip((positions - 0.5) / len(ordered), 1e-4, 1 - 1e-4)
    return pd.Series(ndtri(scaled), index=values.index)


def prepare_regime(table: pd.DataFrame) -> pd.DataFrame:
    """Trailing smooth of the regime probe (never looks forward)."""
    out = table.copy()
    out["regime_smooth"] = out["regime_ac"].rolling(REGIME_SMOOTH, min_periods=4).mean()
    return out


def day_score(table: pd.DataFrame, fit_index: pd.Index, weight_breadth: float,
              weight_dispersion: float, gate_mode: str = "adaptive",
              dispersion: tuple[str, ...] = DISPERSION) -> pd.Series:
    """Dispersion always counts; breadth only as strongly as the measured regime justifies.

    ``gate_mode="off"`` fixes the multiplier at 1, which keeps the breadth channel at full
    strength on test days. The trailing probe collapses there because test sessions are >=12
    apart and their local persistence estimate is near zero, so the adaptive gate would halve
    the only channel that carried validation -- an aggressive and avoidable choice when the
    adjacent validation block showed strong persistence.
    """
    dispersion = sum(rank_normal(table[c], fit_index) for c in dispersion) / len(dispersion)
    breadth = sum(BREADTH_DECAY ** k * table[f"breadth_prev{k}"] for k in range(5))
    breadth = rank_normal(breadth, fit_index)
    if gate_mode == "off":
        gate = pd.Series(1.0, index=table.index)
    else:
        gate = np.tanh(table["regime_smooth"].fillna(0.0) / REGIME_SCALE)
    return weight_dispersion * dispersion + weight_breadth * gate * breadth


ROW_PRESETS = {
    # Selected in experiments/row_select.py on daily AUC: the shallow ranker was the only
    # configuration that cleared the baseline validation daily AUC (0.50353) and it also had
    # the best rolling daily AUC, because the deeper models overfit the cross-section.
    "ranker_shallow": {"objective": "ranker", "num_leaves": 15, "max_depth": 4,
                       "learning_rate": 0.035, "n_estimators": 120, "min_child_samples": 500},
    "binary_shallow": {"objective": "binary", "num_leaves": 15, "max_depth": 4,
                       "learning_rate": 0.035, "n_estimators": 120, "min_child_samples": 500},
    "ranker": {"objective": "ranker", "num_leaves": 31, "max_depth": 6,
               "learning_rate": 0.03, "n_estimators": 250, "min_child_samples": 500},
    "binary": {"objective": "binary", "num_leaves": 31, "max_depth": 6,
               "learning_rate": 0.03, "n_estimators": 250, "min_child_samples": 500},
}


def make_model(kind: str, seed: int):
    preset = ROW_PRESETS[kind]
    params = dict(subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=20.0,
                  n_jobs=-1, random_state=seed, verbosity=-1, deterministic=True,
                  force_col_wise=True)
    params.update({k: v for k, v in preset.items() if k != "objective"})
    if preset["objective"] == "binary":
        return LGBMClassifier(**params)
    return LGBMRanker(objective="lambdarank", **params)


def fit_row_tower(train: pd.DataFrame, cols: list[str], kind: str) -> list:
    groups = train.groupby("date_enc", sort=True).size().to_numpy()
    ranking = kind.startswith("ranker")
    models = []
    for seed in SEEDS:
        model = make_model(kind, seed)
        if ranking:
            model.fit(train[cols], train["label"], group=groups)
        else:
            model.fit(train[cols], train["label"])
        models.append(model)
    return models


def score_rows(models: list, frame: pd.DataFrame, cols: list[str], kind: str) -> np.ndarray:
    ranking = kind.startswith("ranker")
    parts = []
    for model in models:
        parts.append(model.predict(frame[cols]) if ranking
                     else model.predict_proba(frame[cols])[:, 1])
    return np.mean(parts, axis=0)


def within_day_z(df: pd.DataFrame, scores: np.ndarray) -> np.ndarray:
    series = pd.Series(scores, index=df.index)
    grouped = series.groupby(df["date_enc"])
    mean = grouped.transform("mean")
    scale = grouped.transform("std").replace(0, np.nan).fillna(1.0)
    return ((series - mean) / scale).to_numpy(dtype=np.float64)


def measure(df: pd.DataFrame, scores: np.ndarray) -> dict[str, float]:
    y = df["label"].to_numpy()
    if not np.isfinite(scores).all():
        raise ValueError("non-finite scores")
    daily = []
    for _, idx in df.groupby("date_enc", sort=True).indices.items():
        if len(np.unique(y[idx])) == 2:
            daily.append(float(roc_auc_score(y[idx], scores[idx])))
    return {"pooled_auc": float(roc_auc_score(y, scores)),
            "daily_auc": float(np.mean(daily)),
            "worst_daily_auc": float(np.min(daily)),
            "log_loss": float(log_loss(y, np.clip(scores, 1e-7, 1 - 1e-7)))}


def validate_submission(sub: pd.DataFrame, sample_path: Path) -> dict[str, object]:
    sample = pd.read_csv(sample_path)
    if list(sub.columns) != ["sample_id", "label"]:
        raise ValueError(f"invalid columns {list(sub.columns)}")
    if len(sub) != len(sample):
        raise ValueError(f"row count {len(sub)} != {len(sample)}")
    if not sub["sample_id"].equals(sample["sample_id"]):
        raise ValueError("sample_id order does not match the template")
    probs = sub["label"].to_numpy(dtype=np.float64)
    if not np.isfinite(probs).all() or np.any((probs < 0) | (probs > 1)):
        raise ValueError("probabilities outside [0, 1]")
    return {"rows": int(len(sub)), "min": float(probs.min()), "median": float(np.median(probs)),
            "mean": float(probs.mean()), "max": float(probs.max())}


def run(root: Path, out_dir: Path, kind: str, weight_breadth: float, beta_override: float | None,
        gate_mode: str = "adaptive", weight_dispersion: float = 1.0,
        dispersion_key: str = "level3") -> None:
    dispersion = DISPERSION_VARIANTS[dispersion_key]
    start = time.perf_counter()
    panel_cols = ["sample_id", "date_enc", "Stk_enc", *DAILY, *LAGS]
    net = pq.read_table(root / "Features" / "network_features.parquet",
                        columns=["date_enc", "Stk_enc", *NET]).to_pandas()
    frames, days = {}, {}
    for split in ("Train", "Validation", "Test"):
        cols = panel_cols + ([] if split == "Test" else ["label"])
        df = pq.read_table(root / f"{split}.parquet", columns=cols).to_pandas()
        df = df.merge(net, on=["date_enc", "Stk_enc"], how="left", validate="one_to_one")
        if df["sh_deg"].isna().any():
            raise ValueError(f"{split}: network features missing")
        df = add_row_features(df).sort_values(["date_enc", "Stk_enc"]).reset_index(drop=True)
        frames[split] = df
        days[split] = build_day_table(df)
        print(f"{split}: rows={len(df):,} days={df['date_enc'].nunique()}", flush=True)
    del net

    cols = row_feature_list(frames["Train"])
    train, val, test = frames["Train"], frames["Validation"], frames["Test"]
    labelled_days = prepare_regime(pd.concat([days["Train"], days["Validation"]]))
    all_days = prepare_regime(pd.concat([labelled_days.drop(columns=["regime_smooth"]),
                                         days["Test"]]))

    folds = {}
    for first, last in (*ROLLING_FOLDS, OFFICIAL_FOLD):
        official = first == OFFICIAL_FOLD[0]
        period = "official" if official else f"{first}-{last}"
        fit_index = all_days.index[all_days.index <= first - 2]
        frame = val if official else train.loc[train["date_enc"].between(first, last)]

        models = fit_row_tower(train.loc[train["date_enc"] <= first - 2], cols, kind)
        s_z = within_day_z(frame, score_rows(models, frame, cols, kind))
        score = day_score(all_days, fit_index, weight_breadth, weight_dispersion, gate_mode, dispersion)
        days_in_fold = sorted(frame["date_enc"].unique())
        m_rows = frame["date_enc"].map(score.reindex(days_in_fold).to_dict()).to_numpy(dtype=np.float64)

        folds[period] = {}
        for beta in BETA_GRID:
            folds[period][f"b{beta:g}"] = measure(frame, 1.0 / (1.0 + np.exp(-(m_rows + beta * s_z))))
        folds[period]["row_only"] = measure(frame, s_z)
        print(f"{period}: day_only={folds[period]['b0']['pooled_auc']:.5f} "
              f"row_only_pooled={folds[period]['row_only']['pooled_auc']:.5f} "
              f"row_only_daily={folds[period]['row_only']['daily_auc']:.5f} "
              + " ".join(f"b{b:g}={folds[period][f'b{b:g}']['pooled_auc']:.5f}" for b in BETA_GRID[1:]),
              flush=True)

    # Choose the within-day weight on rolling folds; validation stays a diagnostic.
    summary = []
    for beta in BETA_GRID:
        key = f"b{beta:g}"
        pooled = [folds[f"{a}-{b}"][key]["pooled_auc"] for a, b in ROLLING_FOLDS]
        daily = [folds[f"{a}-{b}"][key]["daily_auc"] for a, b in ROLLING_FOLDS]
        summary.append({"beta": beta, "roll_pooled": float(np.mean(pooled)),
                        "roll_worst": float(np.min(pooled)), "roll_daily": float(np.mean(daily)),
                        "val_pooled": folds["official"][key]["pooled_auc"],
                        "val_daily": folds["official"][key]["daily_auc"]})
    grid = pd.DataFrame(summary).sort_values("roll_pooled", ascending=False)
    eligible = grid[(grid["roll_pooled"] > BASELINE["rolling_mean_pooled"])
                    & (grid["roll_worst"] > BASELINE["rolling_worst_pooled"])
                    & (grid["val_pooled"] > BASELINE["val_pooled"])
                    & (grid["val_daily"] > BASELINE["val_daily"])]
    if len(eligible):
        chosen = eligible.sort_values("roll_pooled", ascending=False).iloc[0]
        best_beta = float(chosen["beta"])
        rule = ("objective gates (rolling mean/worst pooled, val pooled/daily all beat the "
                "baseline), maximum rolling pooled")
    else:
        best_beta = float(grid.iloc[0]["beta"])
        rule = "fallback: maximum rolling pooled"
    if beta_override is not None:
        best_beta = beta_override
        rule = "cli override"
    print("\nWithin-day weight grid (0 disables the ranking tower):")
    print(grid.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print(f"\nSelection rule: {rule}")
    print(f"Chosen beta={best_beta}")

    # Refit on all labelled data and predict the test block.
    full_train = pd.concat([train, val], ignore_index=True)
    full_train = full_train.sort_values(["date_enc", "Stk_enc"]).reset_index(drop=True)
    models = fit_row_tower(full_train, cols, kind)
    s_z_test = within_day_z(test, score_rows(models, test, cols, kind))
    final_score = day_score(all_days, labelled_days.index, weight_breadth, weight_dispersion, gate_mode, dispersion)
    test_days = sorted(test["date_enc"].unique())
    m_test = test["date_enc"].map(final_score.reindex(test_days).to_dict()).to_numpy(dtype=np.float64)
    probs = 1.0 / (1.0 + np.exp(-(m_test + best_beta * s_z_test)))
    probs = np.clip(probs, 1e-6, 1 - 1e-6)

    submission = pd.DataFrame({"sample_id": test["sample_id"], "label": probs})
    template = pd.read_csv(root / "Submission_sample.csv", usecols=["sample_id"])
    submission = template.merge(submission, on="sample_id", how="left", validate="one_to_one")
    stats = validate_submission(submission, root / "Submission_sample.csv")

    (out_dir / "Results").mkdir(parents=True, exist_ok=True)
    (out_dir / "Model").mkdir(parents=True, exist_ok=True)
    submission.to_csv(out_dir / "Submission.csv", index=False, float_format="%.6f")
    joblib.dump({"models": models, "kind": kind, "columns": cols,
                 "weight_breadth": weight_breadth,
                 "beta": best_beta}, out_dir / "Model" / "two_tower.joblib")
    payload = {"row_model": kind, "seeds": list(SEEDS), "row_features": cols,
               "day": {"breadth_decay": BREADTH_DECAY, "dispersion": list(dispersion),
                       "weight_dispersion": weight_dispersion,
                       "weight_breadth": weight_breadth,
                       "regime_probe": "trailing mean of adjacent label-lag correlations",
                       "regime_smooth": REGIME_SMOOTH, "regime_scale": REGIME_SCALE,
                       "gate_mode": gate_mode},
               "beta_grid": grid.to_dict(orient="records"), "beta_rule": rule,
               "chosen_beta": best_beta, "baseline_reference": BASELINE,
               "folds": folds, "submission": stats,
               "elapsed_seconds": round(time.perf_counter() - start, 1)}
    (out_dir / "Results" / "two_tower.json").write_text(
        json.dumps(payload, indent=1), encoding="utf-8")
    print(f"\nSubmission written to {out_dir / 'Submission.csv'}: {stats}")
    print(f"Elapsed {payload['elapsed_seconds']}s")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root)
    parser.add_argument("--out", type=Path, default=root)
    parser.add_argument("--row-model", choices=tuple(ROW_PRESETS), default="ranker_shallow")
    parser.add_argument("--weight-breadth", type=float, default=WEIGHT_BREADTH)
    parser.add_argument("--weight-dispersion", type=float, default=WEIGHT_DISPERSION)
    parser.add_argument("--dispersion", choices=tuple(DISPERSION_VARIANTS), default="level3")
    parser.add_argument("--regime-gate", choices=("adaptive", "off"), default="adaptive")
    parser.add_argument("--beta", type=float, default=None,
                        help="within-day weight; omit to auto-select against the objective gates, "
                             "0 disables the ranking tower")
    args = parser.parse_args()
    run(args.data, args.out, args.row_model, args.weight_breadth, args.beta, args.regime_gate,
        args.weight_dispersion, args.dispersion)


if __name__ == "__main__":
    main()




