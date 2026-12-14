"""Rebuild, evaluate or reproduce the V6-A, V6-B and V7-A forecasts from the repo root."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

import diffusion_features as df
import graph_pairs as gp
import market_evaluation as ev
import market_export as export
import market_v5 as v5
import snapshot_features as sf
import two_tower as tt
from regime_models import CANDIDATES, CONTROLS, OUTCOMES, STATES, RegimeModel, persistence_band, regimes

RESULT = Path("Results/V6")
MODEL = Path("Model/V6/regime.joblib")
EXPERIMENT = Path("experiments/regime_v6.json")
FOLD_END = {100: 249, 150: 199, 200: 249, 250: 274}


def load_data():
    day = pd.read_parquet(sf.CACHE / "daily.parquet")
    extra = pd.read_parquet(df.CACHE / "features.parquet")
    np.testing.assert_array_equal(day.index, extra.index)
    rows = pd.read_parquet(sf.CACHE / "rows.parquet")
    np.testing.assert_array_equal(day.n, rows.groupby("date_enc").size())
    return day.join(extra), rows


def groups(day):
    return {"market": np.asarray(STATES)[regimes(day).argmax(1)],
            "persistence": persistence_band(day)}


def measure(day, block, scores, seed):
    y = block.label.to_numpy()
    dates = block.date_enc.to_numpy()
    metrics, wins, subsets = {}, {}, []
    states = groups(day)
    for name, values in scores.items():
        stat, w, pairs, _, daily = ev.block_metrics(y, dates, values)
        metrics[name], wins[name] = stat, w
        for axis, labels in states.items():
            for state in np.unique(labels):
                which = np.flatnonzero(labels == state)
                ix = np.ix_(which, which)
                subsets.append(dict(model=name, axis=axis, state=state, days=len(which),
                                    wins=w[ix].sum(), pairs=pairs[ix].sum(),
                                    pooled=w[ix].sum() / pairs[ix].sum(),
                                    daily=daily[which].mean()))
    distributions = {}
    for control in CONTROLS:
        tests, simulated = ev.paired_tests({**wins, "base": wins[control]}, pairs, seed)
        distributions[control] = simulated
        for name in metrics:
            metrics[name]["vs_" + control] = tests[name]
    return metrics, distributions, subsets


def summarize(folds, draws, subsets, output_dir=RESULT):
    rolling = [str(k) for k in ev.ORIGINS]
    report = {}
    grouped = subsets[subsets.fold.isin(rolling)].groupby(["model", "axis", "state"])
    states = grouped[["days", "wins", "pairs"]].sum()
    states["pooled"] = states.wins / states.pairs
    states["daily"] = grouped.apply(lambda g: np.average(g.daily, weights=g.days), include_groups=False)
    # Pair counts are combined within folds only. Different training origins have different scales.
    states = states.reset_index()
    states["fold"] = "rolling"
    combined = pd.concat([subsets, states], ignore_index=True)
    combined.drop(columns=["wins", "pairs"]).to_csv(output_dir / "states.csv", index=False,
                                                   float_format="%.9f", lineterminator="\n")
    for name, val in folds["250"].items():
        metrics = [folds[k][name] for k in rolling]
        group = states[states.model == name]
        entry = {
            "rolling": np.mean([m["pooled"] for m in metrics]),
            "daily": np.mean([m["daily"] for m in metrics]),
            "sparse": np.mean([m["sparse12"] for m in metrics]),
            "multi_gap": np.mean([m[f"sparse{h}"] for m in metrics for h in (6, 9, 12)]),
            "worst_sparse": min(m["sparse12"] for m in metrics),
            "frozen": folds["frozen"][name]["sparse12"],
            "worst_state": group.loc[group.axis == "market", "pooled"].min(),
            "worst_persistence": group.loc[group.axis == "persistence", "pooled"].min(),
            "large_gap_loss": np.mean([m["large_gap_loss"] for m in metrics]),
            "val_pooled": val["pooled"], "val_daily": val["daily"], "val_sparse": val["sparse12"],
            "val_large_loss": val["large_gap_loss"],
        }
        for control in CONTROLS:
            values = np.mean([draws[k][control][name] for k in rolling], axis=0)
            lo, hi = np.quantile(values, [.025, .975])
            entry["low_vs_" + control], entry["high_vs_" + control] = lo, hi
            entry["wins_vs_" + control] = sum(
                int(folds[k][name]["pooled"] > folds[k][control]["pooled"]) for k in rolling)
        report[name] = entry
    return report


def decision(summary, candidates=CANDIDATES):
    # A release has to hold up against both V5 models.
    stable, trend = [summary[key] for key in CONTROLS]
    checks = {}
    for name in candidates:
        row = summary[name]
        checks[name] = {
            "rolling": row["rolling"] >= stable["rolling"] - .002,
            "sparse": row["sparse"] >= stable["sparse"] - .002,
            "frozen": row["frozen"] >= stable["frozen"] - .002,
            "worst_state": row["worst_state"] >= stable["worst_state"] - .01,
            "extremes": row["large_gap_loss"] <= stable["large_gap_loss"] + .005,
            "validation": row["val_pooled"] >= trend["val_pooled"] - .005,
            "daily": row["val_daily"] >= trend["val_daily"] - .005,
            "wins": row["wins_vs_guard_combined"] >= 2,
        }
    eligible = [key for key, result in checks.items() if all(result.values())]
    selected = max(eligible, key=lambda k: summary[k]["multi_gap"]) if eligible else "guard_combined"
    return {"checks": checks, "eligible": eligible, "selected": selected}


def fit(day, rows, cutoff):
    return RegimeModel().fit(day.loc[:cutoff], rows.loc[rows.date_enc <= cutoff])


def evaluate(day, rows):
    RESULT.mkdir(exist_ok=True, parents=True)
    folds, draws, states, oof, labels, coefficients = {}, {}, [], {}, {}, {}
    for origin, end in FOLD_END.items():
        print("Fitting through", origin - 2, flush=True)
        model = fit(day, rows, origin - 2)
        coefficients[origin] = model.gate.coef_.tolist()
        target = rows[rows.date_enc.between(origin, end)]
        rank = v5.aligned_rank(origin, target)
        scores = model.predict(day.loc[origin:end].drop(columns=OUTCOMES), target.drop(columns="label"), rank)
        scores["dispersion"] = scores.pop("base")
        for name, start, stop in v5.FOLDS:
            if origin != (100 if name == "frozen" else start):
                continue
            mask = target.date_enc.between(start, stop)
            part = {key: score[mask.to_numpy()] for key, score in scores.items()}
            block = target.loc[mask]
            stats, simulated, conditional = measure(day.loc[start:stop], block, part, start + stop)
            folds[name], draws[name] = stats, simulated
            states.extend(dict(fold=name, **r) for r in conditional)
            if name != "frozen":
                oof[name], labels[name] = part, block.label.to_numpy()
            print("Scored", name, {k: round(float(stats[k]["pooled"]), 6)
                                   for k in (*CONTROLS, *CANDIDATES)}, flush=True)
    summary = summarize(folds, draws, pd.DataFrame(states))
    reference = json.loads(Path("experiments/market_v5.json").read_text(encoding="utf-8"))
    for key in CONTROLS:
        for metric in ("rolling", "sparse", "frozen", "worst_sparse", "val_pooled", "val_daily"):
            np.testing.assert_allclose(summary[key][metric], reference["summary"][key][metric], atol=1e-10, rtol=0)
    calibration = {k: v5.estimate_calibration(oof, labels, k) for k in CANDIDATES}
    result = {"decision": decision(summary), "calibration": calibration, "summary": summary,
              "state_order": STATES, "gate_coefficients": coefficients, "folds": folds,
              "bootstrap": {"draws": ev.DRAW_COUNT, "block_days": 5}, "permutations": df.SHUFFLES}
    v5.save_json(EXPERIMENT, result)
    table = pd.DataFrame(summary).T.rename_axis("model")
    table.to_csv(RESULT / "metrics.csv", float_format="%.9f", lineterminator="\n")
    print("Decision", result["decision"], flush=True)
    return result


def score_test(model, calibration, day, rows, verify):
    test = day.loc[275:].drop(columns=OUTCOMES, errors="ignore")
    block = rows.loc[rows.date_enc >= 275].drop(columns="label", errors="ignore")
    panel = gp.panel("Test")
    np.testing.assert_array_equal(block.sample_id, panel.sample_id)
    np.testing.assert_array_equal(block.date_enc, panel.date_enc)
    models, cols = joblib.load(export.RANKER)
    rank = tt.within_day_z(panel, tt.score_rows(models, panel, cols, "ranker_shallow"))
    if not verify:
        np.testing.assert_allclose(v5.aligned_rank(275, block), rank, atol=1e-10, rtol=0)
    predictions = model.predict(test, block, rank)
    manifest = {"training": "Train 0-249", "calibration": "Train OOF 100-249",
                "model_files": {p.as_posix(): export.sha256(p) for p in (MODEL, export.RANKER)},
                "submissions": {}}
    # Check all predictions before replacing any previously verified candidate.
    RESULT.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=RESULT) as temp:
        for name in CANDIDATES:
            params = calibration[name]
            prob = expit(params["intercept"] + params["slope"] * predictions[name])
            check = export.write_submission(Path(temp) / f"{name}.csv", panel.sample_id, prob)
            manifest["submissions"][name] = check
            print("Validated", name, check["rows"], check["sha256"], flush=True)
        path = RESULT / "manifest.json"
        if verify and json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise RuntimeError("Saved manifest differs from reconstructed submissions")
        for name in CANDIDATES:
            (RESULT / name).mkdir(exist_ok=True)
            (Path(temp) / f"{name}.csv").replace(RESULT / name / "Submission.csv")
        if not verify:
            v5.save_json(path, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "evaluate", "export", "predict"], default="all")
    args = parser.parse_args()
    if args.stage == "all":
        gp.cache_rows()
        sf.build()
        df.build()
    if args.stage == "predict":
        day, rows = sf.build(test_only=True)
        day = day.join(df.build(test_only=True), validate="1:1")
    else:
        day, rows = load_data()
        if args.stage != "export":
            evaluate(day, rows)
        if args.stage == "evaluate":
            return
        calibration = json.loads(EXPERIMENT.read_text(encoding="utf-8"))["calibration"]
        MODEL.parent.mkdir(exist_ok=True, parents=True)
        joblib.dump((fit(day, rows, 249), calibration), MODEL, compress=("lzma", 5))
    model, calibration = joblib.load(MODEL)
    if model.v5.cutoff != 249:
        raise ValueError("Unexpected training prefix")
    score_test(model, calibration, day, rows, verify=args.stage == "predict")


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
