"""Compare industry signals and remaining submission candidates against scored V8-B."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import kendalltau
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

import breadth_confirmation as bc
import context_rank as cr
import graph_pairs as gp
import industry_close as ic
import joint_blend as jb
import joint_v8 as v8
import market_evaluation as ev
import market_export as export
import market_v5 as v5
from market_models import BASE, normal_scores
import regime_v6 as v6
import snapshot_features as sf
import two_tower as tt

OUT = Path("Results/V9")
RECORD = Path("experiments/industry_v9.json")
LIVE = "v6c_trend"
A = "mixed"
GAP = .65 - .64340
BOTH = ic.BREADTH + ic.CLOSE
SIGNALS = {"industry_breadth": ic.BREADTH, "industry_close": ic.CLOSE,
           "industry_joint": BOTH, "excess_breadth": ["excess_" + c for c in ic.BREADTH],
           "excess_close": ["excess_" + c for c in ic.CLOSE],
           "excess_joint": ["excess_" + c for c in BOTH], "placebo": ["null_" + c for c in BOTH]}


def adjustments(train, future):
    if train.index.max() > 249 or future.index.min() <= train.index.max() + 1:
        raise ValueError("Training must be limited to Train with a one-day gap")
    if set(future.columns).intersection(v8.OUTCOMES):
        raise ValueError("Labels found during inference")
    # Learn conditional information beyond the common dispersion reference.
    reference = {c: np.sort(train[c].to_numpy()) for c in BASE}
    dispersion = normal_scores(train, reference).mean(1)[:, None]
    y = logit((train.rate * train.n + .5) / (train.n + 1)).to_numpy()
    residual = y - Ridge(alpha=10.).fit(dispersion, y).predict(dispersion)
    keep = 1. - np.tanh(np.maximum(future.persistence.to_numpy(), 0.) / .05)
    out = {}
    for name, cols in SIGNALS.items():
        center = train[cols].mean()
        scale = train[cols].std().clip(lower=1e-8)
        x, new = [((part[cols] - center) / scale).clip(-3, 3).to_numpy() for part in [train, future]]
        # Fixed shrinkage, with the same strength for true and shuffled groups.
        fit = Ridge(alpha=150., fit_intercept=False).fit(x, residual)
        out[name] = .5 * keep * fit.predict(new)
    return pd.DataFrame(out, index=future.index)


def forecast(day, rows, local, origin, end):
    block = rows[rows.date_enc.between(origin, end)]
    if origin == 50:
        train, val = gp.panel("Train"), gp.panel("Validation")
        cols = tt.row_feature_list(train)
        fitted = tt.fit_row_tower(train[train.date_enc <= 48], cols, "ranker_shallow")
        target = pd.concat([train[train.date_enc >= 50], val], ignore_index=True)
        np.testing.assert_array_equal(target.sample_id, block.sample_id)
        rank = tt.within_day_z(target, tt.score_rows(fitted, target, cols, "ranker_shallow"))
    else:
        rank = v5.aligned_rank(origin, block)
    preds = v8.controls(day, rows, origin, end, rank)
    pred, _ = cr.run(*v8.inputs(day, rows, local, origin, end), tags=(A,))
    preds.update(pred)
    preds.update(jb.blend(day, block, preds))
    delta = adjustments(day.loc[:origin - 2], day.loc[origin:end].drop(columns=v8.OUTCOMES))
    for name in SIGNALS:
        preds[name] = preds[LIVE] + block.date_enc.map(delta[name]).to_numpy()
    return block, preds


def schedule_scores(block, preds):
    selected = v8.schedules()
    masks = np.zeros((len(selected), 225))
    masks[np.arange(len(masks))[:, None], selected - 50] = 1.
    y, dates = block.label.to_numpy(), block.date_enc.to_numpy()
    results = {}
    for name, values in preds.items():
        _, wins, pairs, _, _ = ev.block_metrics(y, dates, values)
        results[name] = ev.quadratic(masks, wins) / ev.quadratic(masks, pairs)
    return results


def stress(block, preds):
    results = schedule_scores(block, preds)
    a = results[A] - results[LIVE]
    records = []
    for name, score in results.items():
        delta = score - results[LIVE]
        past_best = np.maximum(a, 0.)
        records.append(dict(model=name, mean=score.mean(), delta=delta.mean(),
                            q05=np.quantile(delta, .05), q95=np.quantile(delta, .95),
                            beat=(delta > 0).mean(), gain_ge_gap=(delta >= GAP).mean(),
                            auc_ge_065=(score >= .65).mean(),
                            mean_if_A_loses=delta[a <= 0].mean(),
                            beat_if_A_loses=(delta[a <= 0] > 0).mean(),
                            beat_A_if_A_wins=(delta[a > 0] > a[a > 0]).mean(),
                            gain_beyond_both=np.maximum(delta - past_best, 0.).mean(),
                            reach_with_A=(np.maximum(delta, a) >= GAP).mean()))
    return pd.DataFrame(records).set_index("model")


def evaluate(day, rows, local):
    folds, sims, states, oof, labels, paired = {}, {}, [], {}, {}, {}
    for origin, end in v6.FOLD_END.items():
        print("Window", origin, end, flush=True)
        block, preds = forecast(day, rows, local, origin, end)
        for key, start, stop in v5.FOLDS:
            if origin != (100 if key == "frozen" else start):
                continue
            mask = block.date_enc.between(start, stop).to_numpy()
            part = block[mask]
            scores = {k: v[mask] for k, v in preds.items()}
            folds[key], sims[key], grouped = v6.measure(day.loc[start:stop], part, scores, start + stop)
            states.extend(dict(fold=key, **r) for r in grouped)
            if key != "frozen":
                oof[key], labels[key] = scores, part.label.to_numpy()
                # Same resamples within fold, so the old reference cancels.
                draws = sims[key]["guard_combined"]
                paired[key] = {k: draws[k] - draws[LIVE] for k in scores}
    summary = v6.summarize(folds, sims, pd.DataFrame(states), output_dir=OUT)
    archive = json.loads(jb.RECORD.read_text(encoding="utf-8"))
    for key, fields in archive["summary"].items():
        for field, value in fields.items():
            np.testing.assert_allclose(summary[key][field], value, rtol=0, atol=1e-10)
    for key in summary:
        sample = np.mean([paired[str(k)][key] for k in ev.ORIGINS], axis=0)
        summary[key]["lo_vs_v8b"], summary[key]["hi_vs_v8b"] = np.quantile(sample, [.025, .975])
    pd.DataFrame(summary).T.rename_axis("model").to_csv(OUT / "metrics.csv", float_format="%.9f", lineterminator="\n")
    decision = v6.decision(summary, candidates=tuple(k for k in SIGNALS if k != "placebo"))
    print("Existing screening", decision["eligible"], flush=True)
    print("18-day simulation", flush=True)
    simulated = stress(*forecast(day, rows, local, 50, 274))
    for record in archive["stress"]["records"]:
        np.testing.assert_allclose(simulated.loc[record["model"], "mean"], record["mean"], atol=1e-10, rtol=0)
    simulated.to_csv(OUT / "paired_18.csv", float_format="%.9f", lineterminator="\n")
    print(simulated[["delta", "beat", "gain_ge_gap", "mean_if_A_loses", "reach_with_A"]].round(5))
    cal = {k: v5.estimate_calibration(oof, labels, k) for k in SIGNALS if k != "placebo"}
    return dict(benchmark=LIVE, reported_score=.64340, target_gap=GAP, summary=summary, folds=folds,
                decision=decision, calibration=cal, paired_18=simulated.to_dict("index"))


def predict(record, day, tags):
    raw = json.loads(v8.RECORD.read_text(encoding="utf-8"))
    base = json.loads(jb.RECORD.read_text(encoding="utf-8"))
    assert base["candidate"] == LIVE
    v8b = jb.from_csv(jb.OUT, base["calibration"])
    v8a = jb.from_csv(v8.RESULT, raw["calibration"])
    v6c = jb.from_csv(bc.RESULT, json.loads(bc.CONFIG.read_text(encoding="utf-8"))["calibration"])
    test = pd.read_parquet("Test.parquet", columns=["sample_id", "date_enc"]).set_index("sample_id").loc[v8b.index]
    test["V8-B"], test["V8-A"], test["V6-C"] = v8b, v8a, v6c
    delta = adjustments(day.loc[:249], day.loc[275:].drop(columns=v8.OUTCOMES))
    for tag in SIGNALS:
        test[tag] = v8b + test.date_enc.map(delta[tag])
    assert np.isfinite(test).all().all()
    means = test.groupby("date_enc").mean()
    i, j = np.triu_indices(len(means), 1)
    audit = {}
    for key in means:
        a, b = means["V8-B"].to_numpy(), means[key].to_numpy()
        audit[key] = dict(day_flips=int(((a[i] - a[j]) * (b[i] - b[j]) < 0).sum()),
                          kendall_distance=float((1 - kendalltau(v8b, test[key]).statistic) / 2))
    v5.save_json(OUT / "disagreement.json", audit)
    for tag in tags:
        cal = record["calibration"][tag]
        prob = expit(cal["intercept"] + cal["slope"] * test[tag])
        file = OUT / ("Submission_V9_" + tag + ".csv")
        stats = export.write_submission(file, test.index, prob.to_numpy())
        v5.save_json(file.with_suffix(".json"), dict(model=tag, base=LIVE, submission=stats))
        print(file, stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("evaluate", "predict"), default="evaluate")
    parser.add_argument("--export", nargs="*", default=[], choices=[k for k in SIGNALS if k != "placebo"])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if not ic.CACHE.exists():
        ic.build()
    if not (sf.CACHE / "daily.parquet").exists():
        sf.build()
    extra = pd.read_csv(ic.CACHE, index_col="date_enc")
    np.testing.assert_array_equal(extra.index, np.arange(293))
    assert np.isfinite(extra).all().all()
    day = pd.read_parquet(sf.CACHE / "daily.parquet").join(extra)
    if args.stage == "evaluate":
        d, rows, local = v8.load()
        record = evaluate(d.join(extra), rows, local)
        v5.save_json(RECORD, record)
    else:
        record = json.loads(RECORD.read_text(encoding="utf-8"))
    predict(record, day, args.export)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
