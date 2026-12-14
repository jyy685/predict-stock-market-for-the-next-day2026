"""V6-C: test market-wide trend evidence with the V5 stock order held fixed."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

import graph_pairs as gp
import market_export as export
import market_v5 as v5
import regime_v6 as v6
import snapshot_features as sf
import two_tower as tt
from market_models import Forecast, normal_scores
from regime_models import CONTROLS, OUTCOMES

RESULT = Path("Results/V6-C")
CONFIG = Path("Model/V6-C/selection.json")
EXPERIMENT = Path("experiments/breadth_confirmation.json")
DEVELOPMENT = ("100", "150")


def market_evidence(rows, ids, center):
    """Compute each snapshot independently. The same stock must have both lag flags."""
    levels, transition = [], []
    for k in range(5):
        flag = rows[f"s{k}"].to_numpy()
        total = np.bincount(ids, weights=flag != 0)
        if (total == 0).any():
            raise ValueError("No observable direction within a snapshot")
        levels.append(np.bincount(ids, weights=flag == 1) / total)
        if k:
            current = rows[f"s{k - 1}"].to_numpy()
            valid = (current != 0) & (flag != 0)
            x = np.bincount(ids, weights=valid & (current == 1))
            y = np.bincount(ids, weights=valid & (flag == 1))
            n = np.bincount(ids, weights=valid)
            transition.append((x / np.maximum(n, 1) - center) * (y / np.maximum(n, 1) - center))
    levels = np.column_stack(levels)
    products = np.column_stack(transition)
    # Stabilise near-neutral windows. One product can dominate, so also count agreeing pairs.
    alignment = products.sum(1) / (np.abs(products).sum(1) + .04)
    agreement = (products > 0).mean(1)
    historical = levels[:, 1:].mean(1) - center
    today = levels[:, 0] - center
    return alignment, agreement, historical, today


def variants(model, day, rows, rank):
    if any(col in day for col in OUTCOMES) or "label" in rows:
        raise ValueError("Prediction frames must exclude labels")
    if day.index.min() < model.cutoff + 2:
        raise ValueError("The evaluation interval overlaps the fitting window")
    ids = day.index.get_indexer(rows.date_enc)
    if ids.min() < 0 or not day.index.is_unique:
        raise ValueError("Missing or duplicate daily observations")
    old = model.predict(day, rows, rank)
    stock = old["guard_stock"]
    rally = old["guard_combined"] - stock
    # Recover the mean of lag-0 breadth fitted on this specific Train prefix.
    center = float(model.center["breadth"])
    alignment, agreement, history, today = market_evidence(rows, ids, center)
    np.testing.assert_allclose(center + today, day.breadth, rtol=0, atol=1e-8)
    sustained = np.clip((agreement - .5) * 2, 0, 1)
    coherence = np.maximum(0., alignment)
    support = np.tanh(np.maximum(history * today, 0.) / .025)
    extreme = np.clip((abs(today) - .15) / .18, 0., 1.)
    shock = np.clip((abs(today - history) - .18) / .20, 0., 1.)
    strong = np.clip((day.persistence.to_numpy() - .025) / .075, 0., 1.)
    gates = {
        "coherent": coherence,
        "three_of_four": sustained,
        "signed": alignment,
        "prior_support": support,
        "exceptional_move": extreme,
        "avoid_shocks": 1. - shock,
        "strong_stock": strong,
        "strong_and_coherent": strong * coherence,
        "strong_or_coherent": np.maximum(strong, coherence),
        "stable_extreme": extreme * (1. - shock),
        "strong_extreme": strong * extreme,
        "consensus": (coherence + support + strong) / 3,
    }
    scores = {key: old[key] for key in (*CONTROLS, "guard_stock")}
    for key, gate in gates.items():
        scores[key] = stock + gate[ids] * rally
    # Check if a sudden market-wide break is better modeled as a reversal.
    width = normal_scores(day, model.reference)[:, 4]
    scores["shock_reversal"] = scores["coherent"] - .10 * (shock * (1 - strong) * width)[ids]
    scores["tail_reversal"] = scores["strong_stock"] - .10 * (extreme * (1 - strong) * width)[ids]
    # Only the daily intercept changes relative to guard_combined.
    first = np.r_[0, np.where(np.diff(ids) != 0)[0] + 1]
    for key, values in scores.items():
        if key == "guard_only":
            continue
        diff = values - scores["guard_combined"]
        if not np.allclose(diff, diff[first][ids], rtol=0, atol=1e-12):
            raise ValueError(f"Unexpected within-day reordering in {key}")
    return scores


def choose(development):
    """Use only 100-149 and 150-199. Reward robustness across gaps and penalize tail inversions."""
    if tuple(development) != DEVELOPMENT:
        raise ValueError("Selection must only use the two development windows")
    scores = {}
    for key in development["100"]:
        if key in (*CONTROLS, "guard_stock"):
            continue
        values = [development[f][key] for f in DEVELOPMENT]
        rolling = np.mean([m["pooled"] for m in values])
        sparse = np.mean([m[f"sparse{gap}"] for m in values for gap in (6, 9, 12)])
        worst = min(m["sparse12"] for m in values)
        loss = np.mean([m["large_gap_loss"] for m in values])
        scores[key] = float(.4 * rolling + .4 * sparse + .2 * worst - .1 * loss)
    return max(scores, key=scores.get), scores


def evaluate():
    RESULT.mkdir(exist_ok=True, parents=True)
    day = pd.read_parquet(sf.CACHE / "daily.parquet").loc[:274]
    rows = pd.read_parquet(sf.CACHE / "rows.parquet", filters=[("date_enc", "<=", 274)])
    folds, simulations, states, oof, labels = {}, {}, [], {}, {}
    frozen = None
    for start, end in v6.FOLD_END.items():
        print("Training prefix through", start - 2, flush=True)
        model = Forecast().fit(day.loc[:start - 2], rows[rows.date_enc <= start - 2])
        part = rows[rows.date_enc.between(start, end)]
        preds = variants(model, day.loc[start:end].drop(columns=OUTCOMES),
                         part.drop(columns="label"), v5.aligned_rank(start, part))
        key = str(start)
        if start == 100:
            later = part.date_enc >= 150
            frozen = part[later], {k: val[later.to_numpy()] for k, val in preds.items()}
            early = part.date_enc < 150
            part = part[early]
            preds = {k: val[early.to_numpy()] for k, val in preds.items()}
        oof[key], labels[key] = preds, part.label.to_numpy()
        first, last = int(part.date_enc.min()), int(part.date_enc.max())
        stats, draws, grouped = v6.measure(day.loc[first:last], part, preds, first + last)
        folds[key], simulations[key] = stats, draws
        states.extend(dict(fold=key, **r) for r in grouped)
        if start == 150:
            selected, utility = choose(folds)
            print("Locked after fold 2:", selected, flush=True)
    block, scores = frozen
    stats, draws, grouped = v6.measure(day.loc[150:249], block, scores, 399)
    folds["frozen"], simulations["frozen"] = stats, draws
    states.extend(dict(fold="frozen", **r) for r in grouped)
    summary = v6.summarize(folds, simulations, pd.DataFrame(states), output_dir=RESULT)
    baseline = json.loads(Path("experiments/market_v5.json").read_text(encoding="utf-8"))
    for key in (*CONTROLS, "guard_stock"):
        for metric in ("rolling", "sparse", "frozen", "worst_sparse", "val_pooled", "val_daily"):
            np.testing.assert_allclose(summary[key][metric], baseline["summary"][key][metric], atol=1e-10, rtol=0)
    cal = v5.estimate_calibration(oof, labels, selected)
    config = {"selected": selected, "selection_folds": list(DEVELOPMENT),
              "calibration": {key: cal[key] for key in ("intercept", "slope")},
              "v5_sha256": {file.name: export.sha256(file) for file in (export.MARKET, export.RANKER)}}
    CONFIG.parent.mkdir(exist_ok=True, parents=True)
    CONFIG.write_text(json.dumps(config, indent=2, allow_nan=False), encoding="utf-8", newline="\n")
    evaluation = v6.decision(summary, candidates=(selected,))
    v5.save_json(EXPERIMENT, {"config": config, "development_utility": utility,
                             "decision": evaluation, "calibration": cal, "summary": summary, "folds": folds})
    pd.DataFrame(summary).T.rename_axis("model").to_csv(RESULT / "metrics.csv",
                                                       float_format="%.9f", lineterminator="\n")
    print("Selected", selected, summary[selected])


def predict(verify):
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    for file in (export.MARKET, export.RANKER):
        if export.sha256(file) != config["v5_sha256"][file.name]:
            raise ValueError("Unexpected V5 model revision")
    day, rows = sf.build(test_only=True)
    panel = gp.panel("Test")
    np.testing.assert_array_equal(panel.sample_id, rows.sample_id)
    model = joblib.load(export.MARKET)["model"]
    if model.cutoff != 249:
        raise ValueError("Only the archived Train-only V5 model is supported")
    fitted, cols = joblib.load(export.RANKER)
    rank = tt.within_day_z(panel, tt.score_rows(fitted, panel, cols, "ranker_shallow"))
    choice = config["selected"]
    score = variants(model, day, rows, rank)[choice]
    cal = config["calibration"]
    probability = expit(cal["intercept"] + cal["slope"] * score)
    RESULT.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=RESULT) as temp:
        path = Path(temp) / "Submission.csv"
        stats = export.write_submission(path, rows.sample_id, probability)
        manifest = {"selected": choice, "submission": stats, "config_sha256": export.sha256(CONFIG)}
        check = RESULT / "manifest.json"
        if verify and json.loads(check.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Prediction differs from archived result")
        path.replace(RESULT / "Submission.csv")
        if not verify:
            v5.save_json(check, manifest)
        print("Verified", choice, stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "cached", "predict"), default="predict")
    args = parser.parse_args()
    if args.stage == "all":
        gp.cache_rows()
        sf.build()
    if args.stage != "predict":
        evaluate()
    predict(verify=args.stage == "predict")


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
