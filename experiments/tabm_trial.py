"""Compare TabM, MLP and the existing LightGBM using identical stock predictors.

Dependencies: torch, tabm==0.0.3, rtdl-num-embeddings, pandas, pyarrow,
NumPy, SciPy, scikit-learn, LightGBM, and the prior factor experiment.

python -B tabm_trial.py --data DATA --factor-project PRIOR_FACTOR_PROJECT
"""

import argparse
from importlib.metadata import version
from pathlib import Path
import sys
from time import perf_counter

from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from tabm import TabM
import torch
from torch import nn
from torch.nn import functional as F


SEEDS = (20261207, 20261208)
INNER_DAYS = 15
MAX_EPOCHS = 16
PATIENCE = 4
BATCH_SIZE = 8192
WIDTH = 96
BRANCHES = 16
DROPOUT = 0.10
LEARNING_RATE = 0.0015
WEIGHT_DECAY = 0.001
BOOTSTRAP_DRAWS = 5000
COMPARISONS = {
    "tabm_minus_mlp": ("tabm", "mlp"),
    "tabm_minus_lightgbm": ("tabm", "lightgbm"),
    "blend_minus_lightgbm": ("lightgbm_tabm_half", "lightgbm"),
}


def make_network(kind, width_in):
    if kind == "tabm":
        return TabM.make(n_num_features=width_in, d_out=1, arch_type="tabm",
                         k=BRANCHES, n_blocks=2, d_block=WIDTH, dropout=DROPOUT)
    if kind == "mlp":
        return nn.Sequential(nn.Linear(width_in, WIDTH), nn.ReLU(), nn.Dropout(DROPOUT),
                             nn.Linear(WIDTH, WIDTH), nn.ReLU(), nn.Dropout(DROPOUT),
                             nn.Linear(WIDTH, 1))
    raise ValueError(f"Unknown architecture: {kind}")


def normalization(frame):
    values = frame.to_numpy(dtype="float32")
    center = values.mean(axis=0)
    scale = values.std(axis=0)
    # Leave the encoded binary indicators unscaled, including rare flags.
    binary = ((values == 0) | (values == 1)).all(axis=0)
    center[binary] = 0
    scale[binary | (scale < 1e-6)] = 1
    return center, scale


def inputs(frame, stats, device):
    center, scale = (np.asarray(part, dtype="float32") for part in stats)
    z = (frame.to_numpy(dtype="float32") - center) / scale
    return torch.as_tensor(np.clip(z, -8, 8), device=device)


@torch.inference_mode()
def probabilities(model, data):
    model.eval()
    predictions = []
    for batch in data.split(BATCH_SIZE):
        probability = model(batch).squeeze(-1).sigmoid()
        # Each TabM branch is trained on its own loss. Inference averages probabilities.
        predictions.append(probability.mean(dim=1) if probability.ndim == 2 else probability)
    return torch.cat(predictions).cpu().numpy()


def learning(kind, seed, x_fit, y_fit, epochs, early_stop=None):
    torch.manual_seed(seed)
    model = make_network(kind, x_fit.shape[1]).to(x_fit.device)
    update = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    order_rng = torch.Generator(device=x_fit.device).manual_seed(seed)
    best_epoch, best_auc = 0, -np.inf
    curve = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x_fit), generator=order_rng, device=x_fit.device)
        for selected in order.split(BATCH_SIZE):
            logits = model(x_fit[selected]).squeeze(-1)
            target = y_fit[selected]
            if logits.ndim == 2:
                target = target[:, None].expand_as(logits)
            loss = F.binary_cross_entropy_with_logits(logits, target)
            update.zero_grad(set_to_none=True)
            loss.backward()
            update.step()
        if early_stop is None:
            continue
        early_x, early_y = early_stop
        auc = float(roc_auc_score(early_y, probabilities(model, early_x)))
        curve.append(auc)
        if auc > best_auc + 1e-5:
            best_epoch, best_auc = epoch, auc
        if epoch - best_epoch >= PATIENCE:
            break
    return model, best_epoch, curve


def checked_auc(labels, scores):
    scores = np.asarray(scores, dtype=np.float64)
    auc = float(roc_auc_score(labels, scores))
    positive = labels == 1
    count = int(positive.sum())
    independent = (rankdata(scores)[positive].sum(dtype=np.float64) - count * (count + 1) / 2) / (
        count * (len(labels) - count)
    )
    if not np.isclose(auc, independent, atol=1e-12, rtol=0):
        raise ValueError(f"AUC disagrees with independent rank calculation ({auc:.16f}, {independent:.16f})")
    return auc


def measure(frame, scores):
    if len(frame) != len(scores) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("The probability predictions do not match the evaluation data")
    target = frame["label"].to_numpy()
    by_date = frame.groupby("date_enc", sort=True).indices
    daily = [checked_auc(target[rows], scores[rows]) for rows in by_date.values()]
    return {
        "pooled_auc": checked_auc(target, scores),
        "daily_auc": float(np.mean(daily)),
        "log_loss": float(F.binary_cross_entropy(torch.tensor(scores, dtype=torch.float64),
                                                 torch.tensor(target, dtype=torch.float64))),
        "daily": [[int(day), value] for day, value in zip(by_date, daily, strict=True)],
    }


def summarize_comparisons(by_period):
    rolling = [values for period, values in by_period.items() if period != "official"]
    models = next(iter(rolling)).keys()
    summary = {}
    for model in models:
        pooled = [fold[model]["pooled_auc"] for fold in rolling]
        daily = [fold[model]["daily_auc"] for fold in rolling]
        summary[model] = {"mean_pooled_auc": float(np.mean(pooled)), "worst_pooled_auc": min(pooled),
                          "mean_daily_auc": float(np.mean(daily)), "worst_daily_auc": min(daily)}
    rng = np.random.default_rng(SEEDS[0])
    contrasts = {}
    for contrast, (model, baseline) in COMPARISONS.items():
        results, draws = {}, []
        for period, values in by_period.items():
            model_days = np.array(values[model]["daily"])
            base_days = np.array(values[baseline]["daily"])
            if not np.array_equal(model_days[:, 0], base_days[:, 0]):
                raise ValueError("AUC deltas must compare the same held-out dates")
            delta = model_days[:, 1] - base_days[:, 1]
            n = len(delta)
            starts = rng.integers(n, size=(BOOTSTRAP_DRAWS, (n + 4) // 5))
            blocks = ((starts[..., None] + np.arange(5)) % n).reshape(BOOTSTRAP_DRAWS, -1)[:, :n]
            sampled = delta[blocks].mean(axis=1)
            results[period] = {
                "mean_daily_delta": float(delta.mean()),
                "pooled_delta": values[model]["pooled_auc"] - values[baseline]["pooled_auc"],
                "daily_delta_95pct": np.quantile(sampled, [0.025, 0.975]).tolist(),
            }
            if period != "official":
                draws.append(sampled)
        results["rolling"] = {
            "mean_daily_delta": summary[model]["mean_daily_auc"] - summary[baseline]["mean_daily_auc"],
            "mean_pooled_delta": summary[model]["mean_pooled_auc"] - summary[baseline]["mean_pooled_auc"],
            "daily_delta_95pct": np.quantile(np.mean(draws, axis=0), [0.025, 0.975]).tolist(),
        }
        contrasts[contrast] = results
    return summary, contrasts


def stage_checkpoint(model, seed, epoch):
    return {"seed": seed, "epochs": epoch,
            "state": {name: value.detach().cpu() for name, value in model.state_dict().items()}}


def verify_checkpoint(path, frame, model_features, expected, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    values = inputs(model_features[checkpoint["columns"]], checkpoint["normalization"], device)
    for kind, trials in checkpoint["models"].items():
        scores = []
        for trial in trials:
            model = make_network(kind, values.shape[1]).to(device)
            model.load_state_dict(trial["state"])
            scores.append(probabilities(model, values))
        np.testing.assert_array_equal(np.mean(scores, axis=0), expected[kind])
        verified = checked_auc(frame["label"].to_numpy(), np.mean(scores, axis=0))
        print(f"checkpoint verified: {kind} official pooled AUC={verified:.6f}", flush=True)


def run(data, prior, output, checkpoint, device):
    sys.path.insert(0, str(prior / "SourceCode"))
    from experiment import KEYS, SEED, TRAIN_FOLDS, load_panel, save_json
    from factor_experiment import INTERACTION, stock_features

    start_time = perf_counter()
    train, official = (load_panel(data, split).reset_index(drop=True) for split in ("Train", "Validation"))
    if set(train["sample_id"]) & set(official["sample_id"]):
        raise ValueError("Train and validation overlap")
    residual = pd.read_parquet(prior / "Features" / "residual_features.parquet").set_index(KEYS, verify_integrity=True)
    train_features = stock_features(train, residual)[INTERACTION]
    official_features = stock_features(official, residual)[INTERACTION]
    saved = pd.read_csv(prior / "Results" / "model_auc.csv").query("model == 'stock_gbdt'").set_index("period")
    settings = dict(num_leaves=15, max_depth=4, learning_rate=0.035, n_estimators=100,
                    min_child_samples=1000, reg_lambda=10, n_jobs=2, random_state=SEED,
                    deterministic=True, force_col_wise=True, verbosity=-1)
    train_dates = train["date_enc"]
    by_period, training = {}, {}
    for first, last in (*TRAIN_FOLDS, (250, 274)):
        period = "official" if first == 250 else f"{first}-{last}"
        outer_fit = train_dates.lt(first - 1)
        inner_first = first - INNER_DAYS - 1
        inner_fit = train_dates.lt(inner_first - 1)
        inner_check = train_dates.between(inner_first, first - 2)
        outer_check = train_dates.between(first, last)
        frame = official if first == 250 else train.loc[outer_check]
        features = official_features if first == 250 else train_features.loc[outer_check]
        print(f"{period}: fit through {first - 2}, choose epochs on {inner_first}–{first - 2}", flush=True)
        lgbm = LGBMClassifier(**settings).fit(train_features.loc[outer_fit], train.loc[outer_fit, "label"])
        predictions = {"lightgbm": lgbm.predict_proba(features)[:, 1]}
        lgbm_metrics = measure(frame, predictions["lightgbm"])
        np.testing.assert_allclose([lgbm_metrics["pooled_auc"], lgbm_metrics["daily_auc"]],
                                   saved.loc[period, ["auc", "daily_auc"]].to_numpy(dtype=float), atol=1e-12, rtol=0)

        inner_stats = normalization(train_features.loc[inner_fit])
        outer_stats = normalization(train_features.loc[outer_fit])
        inner_x = inputs(train_features.loc[inner_fit], inner_stats, device)
        early_x = inputs(train_features.loc[inner_check], inner_stats, device)
        final_x = inputs(train_features.loc[outer_fit], outer_stats, device)
        eval_x = inputs(features, outer_stats, device)
        inner_y = torch.as_tensor(train.loc[inner_fit, "label"].to_numpy(dtype="float32"), device=device)
        early_y = train.loc[inner_check, "label"].to_numpy()
        final_y = torch.as_tensor(train.loc[outer_fit, "label"].to_numpy(dtype="float32"), device=device)
        checkpoint_models, traces = {}, {}
        for kind in ("mlp", "tabm"):
            checkpoint_models[kind], traces[kind], scores = [], [], []
            for seed in SEEDS:
                start_trial = perf_counter()
                selected, epoch, curve = learning(kind, seed, inner_x, inner_y, MAX_EPOCHS, (early_x, early_y))
                del selected
                model, _, _ = learning(kind, seed, final_x, final_y, epoch)
                prob = probabilities(model, eval_x)
                scores.append(prob)
                if period == "official" and checkpoint is not None:
                    checkpoint_models[kind].append(stage_checkpoint(model, seed, epoch))
                trial = {"seed": seed, "selected_epoch": epoch, "inner_pooled_auc_by_epoch": curve,
                         "outer_pooled_auc": checked_auc(frame["label"].to_numpy(), prob),
                         "seconds": round(perf_counter() - start_trial, 2)}
                traces[kind].append(trial)
                print(f"  {kind} seed={seed}, epoch={epoch}, AUC={trial['outer_pooled_auc']:.6f}, {trial['seconds']}s", flush=True)
            predictions[kind] = np.mean(scores, axis=0)
        predictions["lightgbm_tabm_half"] = (predictions["lightgbm"] + predictions["tabm"]) / 2
        by_period[period] = {kind: measure(frame, prob) for kind, prob in predictions.items()}
        training[period] = {"inner_train_last": inner_first - 2, "epoch_selection_dates": [inner_first, first - 2],
                            "refit_last": first - 2, "outer_dates": [first, last], "models": traces}
        for kind, value in by_period[period].items():
            print(f"  {kind} pooled AUC={value['pooled_auc']:.6f}, daily AUC={value['daily_auc']:.6f}", flush=True)
        if period == "official" and checkpoint is not None:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            state = {"columns": INTERACTION, "normalization": [part.tolist() for part in outer_stats],
                     "models": checkpoint_models}
            torch.save(state, checkpoint)
            verify_checkpoint(checkpoint, frame, features, predictions, device)

    summary, contrasts = summarize_comparisons(by_period)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, {"periods": by_period, "rolling_summary": summary, "contrasts": contrasts, "training": training,
                      "settings": {"features": INTERACTION, "seeds": SEEDS, "width": WIDTH, "blocks": 2,
                                   "tabm_branches": BRANCHES, "dropout": DROPOUT, "batch_size": BATCH_SIZE,
                                   "optimizer": "AdamW", "lr": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
                                   "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "inner_days": INNER_DAYS,
                                   "tabm": version("tabm"), "torch": str(torch.__version__), "feature_embeddings": False,
                                   "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                                   "bootstrap": "Paired circular five-date blocks, 5000 draws",
                                   "checkpoint_reproduced": checkpoint is not None,
                                   "seconds": round(perf_counter() - start_time, 2)}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--factor-project", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("tabm_trial_auc.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path(__file__).with_name("tabm_trial_models.pt"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.data, args.factor_project, args.output, args.checkpoint, torch.device(args.device))
