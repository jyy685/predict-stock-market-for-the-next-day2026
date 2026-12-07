"""Compare historical profiles and pairwise ranking on the same rolling folds.

Use the prior factor experiment's dependencies and XGBoost 3.2.0. Example:
python -B history_ranking.py --data DATA --factor-project FACTOR_PROJECT
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier, XGBRanker, __version__ as xgboost_version


MIN_HISTORY_AGE = 26
SPARSE_STEP = 12
HISTORY_WINDOWS = (5, 10)
VARS = {
    "binary_base": (False, False),
    "binary_history": (False, True),
    "pairwise_base": (True, False),
    "pairwise_history": (True, True),
}
INPUTS = ["feature013", "feature011", "industry_move"]


def historical_profile(panel, cutoff):
    # Each profile summarizes a past window. The same profile is used for all rows
    # of a held-out block, and never uses rows from an evaluation or test block.
    by_window = []
    for window in HISTORY_WINDOWS:
        chunk = panel.loc[panel["date_enc"].between(cutoff - window + 1, cutoff)]
        groups = chunk.groupby("Stk_enc", sort=False)
        counts = groups[INPUTS].count()
        averages = groups[INPUTS].mean().where(counts >= (window + 1) // 2)
        averages.columns = [f"past{window}_{column}_mean" for column in INPUTS]
        group_count = counts["feature013"].rename(f"past{window}_count")
        dispersion = groups["industry_move"].std(ddof=0).where(counts["industry_move"] >= (window + 1) // 2)
        by_window.append(pd.concat([averages, group_count, dispersion.rename(f"past{window}_industry_sd")], axis=1))
    return pd.concat(by_window, axis=1)


def add_profiles(inputs, panel, training_history, cutoff):
    profile = historical_profile(training_history, cutoff)
    history = profile.reindex(panel["Stk_enc"].to_numpy()).set_axis(inputs.index)
    for window in HISTORY_WINDOWS:
        count = f"past{window}_count"
        history[count] = history[count].fillna(0)
        history[f"turnover_minus_past{window}"] = inputs["feature011"] - history[f"past{window}_feature011_mean"]
        history[f"move_minus_past{window}"] = inputs["industry_move"].mask(inputs["industry_missing"].eq(1)) - history[
            f"past{window}_industry_move_mean"
        ]
    return pd.concat([inputs, history.astype("float32")], axis=1)


def training_profiles(baseline, train, history):
    # A training row's profile may use observed historical features, never its
    # label or rows dated after that simulated cutoff.
    parts = [add_profiles(baseline.loc[rows.index], rows, history, int(day) - MIN_HISTORY_AGE)
             for day, rows in train.groupby("date_enc", sort=True)]
    return pd.concat(parts).reindex(train.index)


def test_alignment(train, official, test, lag_columns):
    # Report only aggregate window agreement to verify date availability.
    full = pd.concat([frame[["date_enc", "Stk_enc", *lag_columns]]
                      for frame in (train, official, test)])
    by_day = dict(tuple(full.groupby("date_enc", sort=True)))
    dates = sorted(by_day)
    audit = []
    for earlier, later in zip(dates, dates[1:]):
        pair = by_day[later].merge(by_day[earlier], on="Stk_enc", suffixes=("_now", "_past"), validate="one_to_one")
        matches = []
        for shift in range(1, len(lag_columns)):
            x = pair[[f"{name}_past" for name in lag_columns[:-shift]]].to_numpy()
            y = pair[[f"{name}_now" for name in lag_columns[shift:]]].to_numpy()
            known = (x >= 0) & (y >= 0)
            matches.append(float(((x == y) & known).sum() / known.sum()))
        audit.append({"earlier": int(earlier), "later": int(later), "lag_agreement": matches})
    return {
        "date_lag_diagnostic": audit,
        "prior_training_stock_coverage": float(test["Stk_enc"].isin(train["Stk_enc"]).mean()),
        "present_in_last_10_training_days": float(
            test["Stk_enc"].isin(train.loc[train["date_enc"].ge(int(train["date_enc"].max()) - 9), "Stk_enc"]).mean()
        ),
    }


def checked_auc(y, scores):
    observed = float(roc_auc_score(y, scores))
    positive = y == 1
    n = int(positive.sum())
    independent = (rankdata(scores)[positive].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
    if not np.isclose(observed, independent, rtol=0, atol=1e-12):
        raise ValueError("AUC disagrees with its independent rank-sum calculation")
    return observed


def measure(frame, scores):
    dates = frame["date_enc"].to_numpy()
    labels = frame["label"].to_numpy()
    days = frame.groupby("date_enc", sort=True).indices
    daily = [checked_auc(labels[group], scores[group]) for group in days.values()]
    # Average same-fold pooled AUC over every 12-date phase, to remove dependence
    # on one arbitrary sampling offset while approximating a sparse test calendar.
    sparse = []
    for offset in range(SPARSE_STEP):
        keep = (dates - dates.min()) % SPARSE_STEP == offset
        if keep.any():
            sparse.append(checked_auc(labels[keep], scores[keep]))
    return {
        "pooled_auc": checked_auc(labels, scores), "daily_auc": float(np.mean(daily)),
        "sparse_pooled_auc": float(np.mean(sparse)), "sparse_auc_by_phase": sparse,
        "daily": [[int(day), auc] for day, auc in zip(days, daily, strict=True)],
    }


def compare(by_period):
    folds = [models for name, models in by_period.items() if name != "official"]
    rows = {}
    for variant in (*VARS, "prior_lightgbm"):
        stats = pd.DataFrame([fold[variant] for fold in folds])
        rows[variant] = {
            "mean_pooled_auc": float(stats["pooled_auc"].mean()),
            "mean_daily_auc": float(stats["daily_auc"].mean()),
            "worst_pooled_auc": float(stats["pooled_auc"].min()),
            "worst_daily_auc": float(stats["daily_auc"].min()),
        }
        if variant != "prior_lightgbm":
            rows[variant]["mean_sparse_pooled_auc"] = float(stats["sparse_pooled_auc"].mean())
    pairs = {
        "history_for_binary": ("binary_history", "binary_base"),
        "history_for_pairwise": ("pairwise_history", "pairwise_base"),
        "pairwise_with_base": ("pairwise_base", "binary_base"),
        "pairwise_with_history": ("pairwise_history", "binary_history"),
    }
    contrasts = {
        key: {period: {metric: models[right][metric] - models[left][metric]
                       for metric in ("pooled_auc", "daily_auc", "sparse_pooled_auc")}
              for period, models in by_period.items()}
        for key, (right, left) in pairs.items()
    }
    baseline = rows["prior_lightgbm"]
    eligible = {
        variant: sum(fold[variant]["pooled_auc"] > fold["prior_lightgbm"]["pooled_auc"] for fold in folds) >= 2
        and rows[variant]["mean_pooled_auc"] > baseline["mean_pooled_auc"]
        and rows[variant]["worst_pooled_auc"] >= baseline["worst_pooled_auc"]
        and rows[variant]["mean_daily_auc"] >= baseline["mean_daily_auc"]
        for variant in VARS
    }
    return rows, contrasts, eligible


def run(data, prior, output):
    sys.path.insert(0, str(prior / "SourceCode"))
    from experiment import KEYS, LAGS, SEED, TRAIN_FOLDS, load_panel, save_json
    from factor_experiment import INTERACTION, stock_features

    train, official, test = (load_panel(data, split).sort_values(KEYS).reset_index(drop=True)
                             for split in ("Train", "Validation", "Test"))
    split_keys = pd.concat([frame[["sample_id", *KEYS]] for frame in (train, official, test)])
    if split_keys["sample_id"].duplicated().any() or split_keys.duplicated(KEYS).any():
        raise ValueError("The supplied panels overlap")
    audit = test_alignment(train, official, test, LAGS)
    residual = pd.read_parquet(prior / "Features" / "residual_features.parquet").set_index(KEYS, verify_integrity=True)
    old = pd.read_csv(prior / "Results" / "model_auc.csv").query("model == 'stock_gbdt'").set_index("period")
    prior_daily = pd.read_csv(prior / "Results" / "daily_auc.csv").query("model == 'stock_gbdt'")
    train_base = stock_features(train, residual)[INTERACTION]
    official_base = stock_features(official, residual)[INTERACTION]
    source = train[KEYS + INPUTS[:2]].assign(
        industry_move=train_base["industry_move"].mask(train_base["industry_missing"].eq(1))
    )
    fit_history = training_profiles(train_base, train, source)
    # Match tree complexity across the two objectives. Each date is a single
    # ranking group, and only stocks inside that date are paired.
    shared = dict(max_depth=4, max_leaves=15, learning_rate=0.035, n_estimators=100,
                  min_child_weight=64, reg_lambda=10, tree_method="hist",
                  n_jobs=6, random_state=SEED, verbosity=0)
    ranking = dict(objective="rank:pairwise", lambdarank_pair_method="mean", lambdarank_num_pair_per_sample=4)
    by_period, long_horizon, test_profiles = {}, {}, {}
    for first, last in (*TRAIN_FOLDS, (250, 274)):
        external = first == 250
        period = "official" if external else f"{first}-{last}"
        fit = train["date_enc"].lt(first - 1)
        held = train["date_enc"].between(first, last)
        evaluation = official if external else train.loc[held]
        eval_base = official_base if external else train_base.loc[held]
        cutoff = first - MIN_HISTORY_AGE
        eval_history = add_profiles(eval_base, evaluation, source, cutoff)
        daily_old = prior_daily.loc[prior_daily["period"].eq(period)].sort_values("date_enc")
        if (int(old.at[period, "rows"]) != len(evaluation)
                or not np.array_equal(daily_old["date_enc"], np.sort(evaluation["date_enc"].unique()))
                or not np.isclose(daily_old["auc"].mean(), old.at[period, "daily_auc"], atol=1e-12, rtol=0)):
            raise ValueError("Prior LightGBM baseline population disagrees")
        result = {"prior_lightgbm": {"pooled_auc": float(old.at[period, "auc"]),
                                    "daily_auc": float(old.at[period, "daily_auc"])}}
        test_profiles[period] = {"cutoff": cutoff, "scored_rows": len(evaluation),
                                 "past10_nonmissing_share": float(eval_history["past10_count"].ge(5).mean())}
        if first == TRAIN_FOLDS[0][0]:
            rest = train["date_enc"].ge(first)
            long_panel = pd.concat([train.loc[rest], official], ignore_index=True)
            long_base = pd.concat([train_base.loc[rest], official_base], ignore_index=True)
            long_history = add_profiles(long_base, long_panel, source, cutoff)
        for name, (rank, history) in VARS.items():
            model = XGBRanker(**shared, **ranking) if rank else XGBClassifier(**shared, objective="binary:logistic")
            x_fit = (fit_history if history else train_base).loc[fit]
            y_fit = train.loc[fit, "label"]
            if rank:
                model.fit(x_fit, y_fit, qid=train.loc[fit, "date_enc"].to_numpy())
            else:
                model.fit(x_fit, y_fit)
            eval_inputs = eval_history if history else eval_base
            scores = model.predict(eval_inputs) if rank else model.predict_proba(eval_inputs)[:, 1]
            result[name] = measure(evaluation, scores)
            if first == TRAIN_FOLDS[0][0]:
                long_x = long_history if history else long_base
                long_scores = model.predict(long_x) if rank else model.predict_proba(long_x)[:, 1]
                long_horizon[name] = measure(long_panel, long_scores)
            print(period, name, *(f"{result[name][m]:.6f}" for m in ("pooled_auc", "daily_auc", "sparse_pooled_auc")),
                  flush=True)
        by_period[period] = result

    summary, contrasts, eligible = compare(by_period)
    frozen_test = historical_profile(source, int(train["date_enc"].max()))
    audit["test_rows_with_5_past10"] = int(frozen_test["past10_count"].reindex(test["Stk_enc"]).ge(5).sum())
    result = {
        "settings": {"xgboost": xgboost_version, "model": shared, "ranking": ranking, "base_features": INTERACTION,
                     "added_features": fit_history.columns.difference(train_base.columns).tolist(),
                     "minimum_profile_age_encoded": MIN_HISTORY_AGE, "sparse_phase_step": SPARSE_STEP,
                     "profile_windows": HISTORY_WINDOWS, "date_note": "Test dates have at least a 12-session gap per course description.",
                     "test_use": "Unlabeled timing and coverage audit only. No test samples feed model or profile fits."},
        "history_availability": {"holdouts": test_profiles, "test": audit},
        "periods": by_period, "rolling_summary": summary, "contrasts": contrasts,
        "frozen_100_to_274": long_horizon,
        "beats_prior_lightgbm_gate": eligible,
        "candidate_rule": "Improve pooled AUC in >=2 rolling folds, raise mean and preserve worst pooled AUC, "
                          "and preserve mean daily AUC. Official validation is diagnostic.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--factor-project", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("history_ranking_auc.json"))
    args = parser.parse_args()
    run(args.data, args.factor_project, args.output)
