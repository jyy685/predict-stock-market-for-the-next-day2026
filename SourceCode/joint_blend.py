"""Test whether the V8 single-score ranker adds to V5 or V6-C."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import breadth_confirmation as bc
import context_rank as cr
import joint_v8 as v8
import market_export as export
import market_v5 as v5
import regime_v6 as v6
import snapshot_features as sf


OUT = v8.RESULT / "blend"
RECORD = Path("experiments/joint_blend.json")
BLENDS = ("v5_25", "v5_50", "v6c_25", "v6c_50", "v6c_trend")


def mix_weight(tag, day, block):
    amount = tag.split("_")[1]
    if amount == "trend":
        return .5 * np.tanh(block.date_enc.map(day.persistence).clip(lower=0.).to_numpy() / .05)
    return float(amount) / 100


def blend(day, block, preds):
    # Match the coefficient of the shared reference dispersion before mixing.
    score = preds[v8.PRIMARY] / .24
    mixes = {}
    for tag in BLENDS:
        old = preds["strong_and_coherent" if tag.startswith("v6c_") else "guard_combined"]
        weight = mix_weight(tag, day, block)
        mixes[tag] = (1. - weight) * old + weight * score
    return mixes


def evaluate():
    OUT.mkdir(exist_ok=True, parents=True)
    day, rows, local = v8.load()
    blocks, oof, labels = {}, {}, {}
    for origin, end in v6.FOLD_END.items():
        print("Combining", origin, end, flush=True)
        block = rows[rows.date_enc.between(origin, end)]
        preds = v8.controls(day, rows, origin, end, v5.aligned_rank(origin, block))
        scores, _ = cr.run(*v8.inputs(day, rows, local, origin, end), tags=(v8.PRIMARY,))
        preds.update(scores)
        preds.update(blend(day, block, preds))
        key = str(origin)
        if origin == 100:
            later = block.date_enc.to_numpy() >= 150
            blocks["frozen"] = block[later], {k: v[later] for k, v in preds.items()}
            block = block[~later]
            preds = {k: v[~later] for k, v in preds.items()}
        blocks[key] = block, preds
        oof[key], labels[key] = preds, block.label.to_numpy()
    folds, sims, groups = {}, {}, []
    for key, (block, scores) in blocks.items():
        first, last = int(block.date_enc.min()), int(block.date_enc.max())
        stat, draws, grouped = v6.measure(day.loc[first:last], block, scores, first + last)
        folds[key], sims[key] = stat, draws
        groups.extend(dict(fold=key, **r) for r in grouped)
    summary = v6.summarize(folds, sims, pd.DataFrame(groups), output_dir=OUT)
    decision = v6.decision(summary, candidates=BLENDS)
    pd.DataFrame(summary).T.rename_axis("model").to_csv(OUT / "metrics.csv",
                                                       float_format="%.9f", lineterminator="\n")
    # Only release V6-C combinations. V5 blends are sensitivity checks.
    allowed = [k for k in decision["eligible"] if k.startswith("v6c_")]
    candidate = max(allowed, key=lambda k: summary[k]["multi_gap"]) if allowed else "v6c_25"
    cal = v5.estimate_calibration(oof, labels, candidate)
    print("Research candidate", candidate, decision, flush=True)
    short = v8.stress(day, rows, local, blender=blend)
    record = dict(candidate=candidate, calibration=cal, decision=decision,
                  summary=summary, folds=folds, stress=short)
    v5.save_json(RECORD, record)
    return record


def from_csv(folder, cal):
    path = folder / "Submission.csv"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest["submission"]["sha256"] != export.sha256(path):
        raise ValueError(f"Submission hash mismatch in {folder}")
    x = pd.read_csv(path).set_index("sample_id")
    assert x.index.is_unique and x.label.between(0, 1, inclusive="neither").all()
    return (logit(x.label) - cal["intercept"]) / cal["slope"]


def predict(record, verify=False):
    main = json.loads(v8.RECORD.read_text(encoding="utf-8"))
    for k in (*v8.CONTROLS, v8.PRIMARY):
        for field, value in main["summary"][k].items():
            np.testing.assert_allclose(value, record["summary"][k][field], atol=1e-10, rtol=0)
    old = json.loads(bc.CONFIG.read_text(encoding="utf-8"))
    assert old["selected"] == "strong_and_coherent" and main["primary"] == v8.PRIMARY
    original, novel = (from_csv(bc.RESULT, old["calibration"]),
                       from_csv(v8.RESULT, main["calibration"]))
    np.testing.assert_array_equal(original.index, novel.index)
    day = pd.read_parquet(sf.CACHE / "daily.parquet", columns=["persistence"]).loc[275:]
    block = pd.read_parquet("Test.parquet", columns=["sample_id", "date_enc"]).set_index("sample_id")
    block = block.loc[novel.index]
    candidate, cal = record["candidate"], record["calibration"]
    assert candidate.startswith("v6c_") and cal["slope"] > 0
    weight = mix_weight(candidate, day, block)
    score = (1. - weight) * original + weight * novel / .24
    prob = expit(cal["intercept"] + cal["slope"] * score)
    with TemporaryDirectory(dir=OUT) as temp:
        path = Path(temp) / "Submission.csv"
        stats = export.write_submission(path, novel.index, prob.to_numpy())
        dest = OUT / "Submission.csv"
        if verify and stats["sha256"] != export.sha256(dest):
            raise ValueError("Blend differs from the archived file")
        if not verify:
            path.replace(dest)
    matrix = pd.DataFrame(dict(v6c=original, mixed=novel, blend=score, date=block.date_enc))
    means = matrix.groupby("date").mean()
    assert len(means) == 18
    flips = {}
    for key in ("mixed", "blend"):
        x, y = [means[c].to_numpy() for c in ("v6c", key)]
        a, b = np.triu_indices(len(x), 1)
        flips[key] = int(((x[a] - x[b]) * (y[a] - y[b]) < 0).sum())
    manifest = dict(candidate=candidate, submission=stats, reversed_mean_pairs_vs_v6c=flips)
    check = OUT / "manifest.json"
    if verify and manifest != json.loads(check.read_text(encoding="utf-8")):
        raise ValueError("Blend manifest differs")
    if not verify:
        v5.save_json(check, manifest)
    print("Checked", candidate, stats, flips)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("evaluate", "predict"), default="predict")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.stage == "evaluate":
            predict(evaluate())
        else:
            predict(json.loads(RECORD.read_text(encoding="utf-8")), verify=True)
