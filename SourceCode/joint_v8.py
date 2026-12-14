"""V8 Train-only experiments. Run from the repository root."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

import breadth_confirmation as bc
import context_rank as cr
import graph_pairs as gp
import joint_rank as jr
import market_evaluation as ev
import market_export as export
import market_v5 as v5
import regime_v6 as v6
import snapshot_features as sf
import two_tower as tt
from market_models import Forecast
from regime_models import OUTCOMES

RESULT = Path("Results/V8")
RECORD = Path("experiments/joint_v8.json")
CONTROLS = ("guard_only", "guard_combined", "strong_and_coherent")
PRIMARY = "mixed"
TARGET_GAIN = .65 - .64117


def load():
    day = pd.read_parquet(sf.CACHE / "daily.parquet").loc[:274].join(cr.prices(["Train", "Validation"]))
    rows = pd.read_parquet(sf.CACHE / "rows.parquet", filters=[("date_enc", "<=", 274)])
    np.testing.assert_array_equal(day.n, rows.groupby("date_enc").size())
    assert np.isfinite(day).all().all() and rows.label.notna().all()
    return day, rows, jr.augment(rows.drop(columns="label"))


def controls(day, rows, origin, end, rank):
    train = rows[rows.date_enc <= origin - 2]
    model = Forecast().fit(day.loc[:origin - 2], train)
    part = rows[rows.date_enc.between(origin, end)]
    preds = bc.variants(model, day.loc[origin:end].drop(columns=OUTCOMES),
                        part.drop(columns="label"), rank)
    return {name: preds[name] for name in CONTROLS}


def inputs(day, rows, local, origin, end):
    w = rows.date_enc <= origin - 2
    t = rows.date_enc.between(origin, end)
    obs = day.drop(columns=OUTCOMES)
    return obs.loc[:origin - 2], local[w], rows.label[w].to_numpy(), obs.loc[origin:end], local[t]


def schedules(start=50, stop=274, size=5000, seed=8713):
    """Uniform over sorted 18-subsets with a minimum gap of 12 observed sessions."""
    rng = np.random.default_rng(seed)
    pool = np.arange(start, stop + 1 - 11 * 17)
    days = np.sort(np.stack([rng.choice(pool, size=18, replace=False) for _ in range(size)]), axis=1)
    days += np.arange(18) * 11
    assert np.diff(days, axis=1).min() >= 12 and days.min() >= start and days.max() <= stop
    return days


def stress(day, rows, local, blender=None):
    # One small fitting prefix leaves enough consecutive days to reproduce
    # the minimum test gaps. No score is used to fit, recalibrate or tune V8.
    print("18-date stress test, fit through 48", flush=True)
    train, val = gp.panel("Train"), gp.panel("Validation")
    cols = tt.row_feature_list(train)
    models = tt.fit_row_tower(train[train.date_enc <= 48], cols, "ranker_shallow")
    target = pd.concat([train[train.date_enc >= 50], val], ignore_index=True)
    block = rows[rows.date_enc >= 50]
    np.testing.assert_array_equal(target.sample_id, block.sample_id)
    rank = tt.within_day_z(target, tt.score_rows(models, target, cols, "ranker_shallow"))
    preds = controls(day, rows, 50, 274, rank)
    args = inputs(day, rows, local, 50, 274)
    tags = (PRIMARY, "adaptive_price", "mixed_no_price", "mixed_pooled") if blender is None else (PRIMARY,)
    more, audit = cr.run(*args, tags=tags)
    preds.update(more)
    if blender:
        preds.update(blender(day, block, preds))
    selected = schedules()
    masks = np.zeros((len(selected), 225))
    masks[np.arange(len(masks))[:, None], selected - 50] = 1.
    y, dates = block.label.to_numpy(), block.date_enc.to_numpy()
    results = {}
    for name, values in preds.items():
        _, wins, pairs, _, _ = ev.block_metrics(y, dates, values)
        results[name] = ev.quadratic(masks, wins) / ev.quadratic(masks, pairs)
    report = []
    for key, value in results.items():
        diff = value - results["guard_combined"]
        report.append(dict(model=key, mean=value.mean(), median=np.median(value),
                           mean_delta=diff.mean(), median_delta=np.median(diff),
                           q05_delta=np.quantile(diff, .05), q95_delta=np.quantile(diff, .95),
                           beat_v5=(diff > 0).mean(), gain_ge_gap=(diff >= TARGET_GAIN).mean(),
                           auc_ge_065=(value >= .65).mean()))
    dest = "stress.csv" if blender is None else "blend_stress.csv"
    pd.DataFrame(report).to_csv(RESULT / dest, index=False, float_format="%.9f", lineterminator="\n")
    return dict(fit_through=48, first=50, last=274, schedules=len(selected), min_gap=12,
                paired_against="guard_combined", pair_audit=audit, records=report)


def evaluate():
    RESULT.mkdir(exist_ok=True, parents=True)
    day, rows, local = load()
    blocks, audits, oof, labels = {}, {}, {}, {}
    for origin, end in v6.FOLD_END.items():
        print("Predicting", origin, end, flush=True)
        block = rows[rows.date_enc.between(origin, end)]
        preds = controls(day, rows, origin, end, v5.aligned_rank(origin, block))
        args = inputs(day, rows, local, origin, end)
        raw, audit = jr.run(*args)
        more, check = cr.run(*args)
        assert audit == check
        preds.update(raw)
        preds.update(more)
        key = str(origin)
        audits[key] = audit
        if origin == 100:
            later = block.date_enc.to_numpy() >= 150
            blocks["frozen"] = block[later], {k: v[later] for k, v in preds.items()}
            block = block[~later]
            preds = {k: v[~later] for k, v in preds.items()}
        blocks[key] = block, preds
        oof[key] = {PRIMARY: preds[PRIMARY]}
        labels[key] = block.label.to_numpy()
        print(key, "primary", ev.block_metrics(labels[key], block.date_enc.to_numpy(),
                                               preds[PRIMARY])[0], flush=True)
    folds, sims, groups = {}, {}, []
    for key, (block, scores) in blocks.items():
        first, last = int(block.date_enc.min()), int(block.date_enc.max())
        stat, draws, grouped = v6.measure(day.loc[first:last], block, scores, first + last)
        folds[key], sims[key] = stat, draws
        groups.extend(dict(fold=key, **r) for r in grouped)
    summary = v6.summarize(folds, sims, pd.DataFrame(groups), output_dir=RESULT)
    prior = json.loads(bc.EXPERIMENT.read_text(encoding="utf-8"))["summary"]
    for control in CONTROLS:
        for metric in prior[control]:
            np.testing.assert_allclose(summary[control][metric], prior[control][metric], rtol=0, atol=1e-10)
    decision = v6.decision(summary, candidates=(PRIMARY,))
    cal = v5.estimate_calibration(oof, labels, PRIMARY)
    pd.DataFrame(summary).T.rename_axis("model").to_csv(RESULT / "metrics.csv",
                                                       float_format="%.9f", lineterminator="\n")
    print(summary[PRIMARY], decision, flush=True)
    short = stress(day, rows, local)
    record = dict(primary=PRIMARY, target_gain=TARGET_GAIN, pooled_pairs=audits,
                  within_pairs=400000, soft_within_pairs=100000, decision=decision,
                  max_boundary_error_train=day.loc[:249].boundary_error.max(),
                  calibration=cal, summary=summary, folds=folds, stress=short)
    v5.save_json(RECORD, record)
    return record


def export_test(record, verify):
    """Refit the chosen research specification on Train only and infer days independently."""
    choice = record["primary"]
    assert choice == PRIMARY
    day = pd.read_parquet(sf.CACHE / "daily.parquet").loc[:249].drop(columns=OUTCOMES)
    day = day.join(cr.prices(["Train"]))
    rows = pd.read_parquet(sf.CACHE / "rows.parquet", filters=[("date_enc", "<", 250)])
    assert len(rows) == 794935 and rows.date_enc.max() == 249
    test, future = sf.build(test_only=True)
    test = test.join(cr.prices(["Test"]))
    train_x, test_x = jr.augment(rows.drop(columns="label")), jr.augment(future)
    scores, audit = cr.run(day, train_x, rows.label.to_numpy(), test, test_x, tags=(choice,))
    cal = record["calibration"]
    assert cal["slope"] > 0
    prob = expit(cal["intercept"] + cal["slope"] * scores[choice])
    with TemporaryDirectory(dir=RESULT) as temp:
        path = Path(temp) / "Submission.csv"
        stats = export.write_submission(path, future.sample_id, prob)
        manifest = dict(primary=choice, training_rows=len(rows), fit_through=249, pooled_pairs=audit,
                        test_days=len(test), submission=stats)
        check = RESULT / "manifest.json"
        if verify and json.loads(check.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Prediction differs from archived result")
        if not verify:
            path.replace(RESULT / "Submission.csv")
            v5.save_json(check, manifest)
        print("Checked", choice, stats, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "cached", "predict"), default="predict")
    args = parser.parse_args()
    if args.stage == "all":
        gp.cache_rows()
        sf.build()
    if args.stage == "predict":
        if not (sf.CACHE / "rows.parquet").exists() or not (sf.CACHE / "daily.parquet").exists():
            sf.build()
        record = json.loads(RECORD.read_text(encoding="utf-8"))
        export_test(record, True)
    else:
        record = evaluate()
        export_test(record, False)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
