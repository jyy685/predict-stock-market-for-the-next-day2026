"""Compare training windows for the previous shallow LightGBM.

Run with the previous factor experiment's dependency environment:
python -B training_window.py --data DATA --factor-project FACTOR_PROJECT

FACTOR_PROJECT is the previous factor_project directory with SourceCode,
Features/residual_features.parquet and Results/model_auc.csv. The JSON
results are saved beside this script unless --output is provided.
"""

import argparse
from pathlib import Path
import sys

from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score


VARIANTS = ("expanding", "last_60", "exp_decay_60")
BASELINE = VARIANTS[0]


def training_sample(dates, first, variant):
    # Reserve the last decision date before evaluation, as in the stock baseline.
    last = first - 2
    keep = dates <= last
    weights = None
    if variant == "last_60":
        keep &= dates >= last - 59
        if dates[keep].nunique() != 60:
            raise ValueError("Short training window does not contain 60 dates")
    if variant == "exp_decay_60":
        weights = np.exp2((dates[keep].to_numpy(dtype=float) - last) / 60)
        weights /= weights.mean()
    return keep, weights


def metrics(y, scores, day_indices):
    pooled = roc_auc_score(y, scores)
    positive = y == 1
    n_pos = int(positive.sum())
    rank_auc = (rankdata(scores)[positive].sum() - n_pos * (n_pos + 1) / 2) / (
        n_pos * (len(y) - n_pos)
    )
    if not np.isclose(pooled, rank_auc, atol=1e-12, rtol=0):
        raise ValueError("Pooled AUC does not match the independent rank-sum calculation")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Invalid probability")
    daily = np.array([roc_auc_score(y[idx], scores[idx]) for idx in day_indices])
    return {"pooled_auc": float(pooled), "mean_daily_auc": float(daily.mean())}, daily


def bootstrap_delta(delta, rng):
    # Pair predictions by day and resample contiguous five-date blocks.
    n = len(delta)
    starts = rng.integers(0, n, size=(5000, (n + 4) // 5))
    windows = ((starts[..., None] + np.arange(5)) % n).reshape(5000, -1)[:, :n]
    return delta[windows].mean(axis=1)


def run(data, factor_project, output):
    sys.path.insert(0, str(factor_project / "SourceCode"))
    from experiment import KEYS, SEED, TRAIN_FOLDS, load_panel, save_json
    from factor_experiment import INTERACTION, stock_features

    input_features = pd.read_parquet(factor_project / "Features" / "residual_features.parquet")
    residual = input_features.set_index(KEYS, verify_integrity=True)
    saved = pd.read_csv(factor_project / "Results" / "model_auc.csv")
    expected = saved.loc[saved["model"] == "stock_gbdt"].set_index("period")
    train = load_panel(data, "Train").reset_index(drop=True)
    train_dates = train["date_enc"]
    if train.duplicated(KEYS).any() or not np.array_equal(np.sort(train_dates.unique()), np.arange(250)):
        raise ValueError("Unexpected training dates or duplicate panel keys")
    train_features = stock_features(train, residual)[INTERACTION]
    settings = dict(num_leaves=15, max_depth=4, learning_rate=0.035, n_estimators=100,
                    min_child_samples=1000, reg_lambda=10, n_jobs=2, random_state=SEED,
                    deterministic=True, force_col_wise=True, verbosity=-1)
    result = {"features": INTERACTION, "lightgbm": settings, "periods": {}, "daily_auc": {},
              "training_boundary": "Last eligible decision date is first evaluation date minus two",
              "bootstrap": "Paired circular five-date blocks, 5000 draws, descriptive 95% interval"}
    rng = np.random.default_rng(SEED)
    rolling_draws = {variant: [] for variant in VARIANTS[1:]}

    def evaluate(first, last, evaluation, inputs):
        period = "official" if first == 250 else f"{first}-{last}"
        if evaluation.duplicated(KEYS).any():
            raise ValueError(f"{period}: duplicate evaluation keys")
        days = evaluation.groupby("date_enc", sort=True).indices
        if list(days) != list(range(first, last + 1)):
            raise ValueError(f"{period}: missing evaluation date")
        y = evaluation["label"].to_numpy()
        results, by_day = {}, {}
        for variant in VARIANTS:
            keep, weights = training_sample(train_dates, first, variant)
            model = LGBMClassifier(**settings)
            model.fit(train_features.loc[keep], train.loc[keep, "label"], sample_weight=weights)
            scores = model.predict_proba(inputs)[:, 1]
            results[variant], by_day[variant] = metrics(y, scores, list(days.values()))
            results[variant]["training_dates"] = [int(train_dates[keep].min()), int(train_dates[keep].max())]
            results[variant]["training_rows"] = int(keep.sum())
        if not np.allclose([results[BASELINE]["pooled_auc"], results[BASELINE]["mean_daily_auc"]],
                           expected.loc[period, ["auc", "daily_auc"]].to_numpy(dtype=float),
                           atol=1e-10, rtol=0):
            raise ValueError(f"{period}: expanding baseline differs from the prior experiment")
        for variant in VARIANTS[1:]:
            draws = bootstrap_delta(by_day[variant] - by_day[BASELINE], rng)
            results[variant]["daily_delta_95pct"] = np.quantile(draws, [0.025, 0.975]).tolist()
            if period != "official":
                rolling_draws[variant].append(draws)
        result["periods"][period] = results
        result["daily_auc"][period] = {
            "dates": [int(day) for day in days],
            "by_window": {key: value.tolist() for key, value in by_day.items()},
        }
        print(period, pd.DataFrame(results).loc[["pooled_auc", "mean_daily_auc"]].to_string(), flush=True)
        return results

    rolling = []
    for first, last in TRAIN_FOLDS:
        mask = train_dates.between(first, last)
        rolling.append(evaluate(first, last, train.loc[mask], train_features.loc[mask]))
    summary = {}
    baseline_daily = np.array([period[BASELINE]["mean_daily_auc"] for period in rolling])
    for variant in VARIANTS:
        fold_daily = np.array([period[variant]["mean_daily_auc"] for period in rolling])
        summary[variant] = {
            "mean_daily_auc": float(fold_daily.mean()), "worst_daily_auc": float(fold_daily.min()),
            "mean_pooled_auc": float(np.mean([period[variant]["pooled_auc"] for period in rolling])),
            "daily_folds_above_baseline": int((fold_daily > baseline_daily).sum()),
        }
        if variant != BASELINE:
            draws = np.mean(rolling_draws[variant], axis=0)
            summary[variant]["daily_delta_95pct"] = np.quantile(draws, [0.025, 0.975]).tolist()
    eligible = [BASELINE] + [
        variant for variant in VARIANTS[1:]
        if summary[variant]["daily_folds_above_baseline"] >= 2
        and summary[variant]["mean_daily_auc"] > summary[BASELINE]["mean_daily_auc"]
        and summary[variant]["worst_daily_auc"] >= summary[BASELINE]["worst_daily_auc"]
    ]
    result["rolling_summary"] = summary
    result["rolling_diagnostic_selection"] = max(eligible, key=lambda variant: summary[variant]["mean_daily_auc"])
    result["selection_rule"] = ("Change the window for daily ranking only if it improves at least two folds, "
                                "raises the mean daily AUC and preserves the worst-fold daily AUC. "
                                "The previously inspected official period is diagnostic.")
    print("Rolling daily ranking diagnostic:", result["rolling_diagnostic_selection"], flush=True)

    official = load_panel(data, "Validation").reset_index(drop=True)
    if set(official["sample_id"]) & set(train["sample_id"]):
        raise ValueError("Official validation shares sample IDs with training")
    evaluate(250, 274, official, stock_features(official, residual)[INTERACTION])
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--factor-project", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("training_window_auc.json"))
    args = parser.parse_args()
    run(args.data, args.factor_project, args.output)
