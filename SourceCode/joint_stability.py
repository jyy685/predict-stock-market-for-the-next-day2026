"""Re-run only the two locked V8 specifications with independent pair draws."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import context_rank as cr
import joint_blend as jb
import joint_rank as jr
import joint_v8 as v8
import market_v5 as v5
import regime_v6 as v6


def main():
    day, rows, local = v8.load()
    baseline = json.loads(jb.RECORD.read_text(encoding="utf-8"))
    choice = baseline["candidate"]
    seeds = [jr.SEED + 1000 * i for i in range(4)]
    folds, simulations, groups = {}, {}, []
    for origin, end in v6.FOLD_END.items():
        print("Repeated fits", origin, flush=True)
        block = rows[rows.date_enc.between(origin, end)]
        preds = v8.controls(day, rows, origin, end, v5.aligned_rank(origin, block))
        args = v8.inputs(day, rows, local, origin, end)
        for seed in seeds:
            raw, _ = cr.run(*args, tags=(v8.PRIMARY,), seed=seed)
            blend = jb.blend(day, block, {**preds, **raw})
            preds[f"A_{seed}"] = raw[v8.PRIMARY]
            preds[f"B_{seed}"] = blend[choice]
        for key, start, stop in v5.FOLDS:
            source = 100 if key == "frozen" else start
            if origin != source:
                continue
            mask = block.date_enc.between(start, stop).to_numpy()
            scores = {k: v[mask] for k, v in preds.items()}
            stat, draws, grouped = v6.measure(day.loc[start:stop], block[mask], scores, start + stop)
            folds[key], simulations[key] = stat, draws
            groups.extend(dict(fold=key, **r) for r in grouped)
    with TemporaryDirectory() as temp:
        summary = v6.summarize(folds, simulations, pd.DataFrame(groups), output_dir=Path(temp))
    for alias, model in [("A", v8.PRIMARY), ("B", choice)]:
        for field, value in baseline["summary"][model].items():
            np.testing.assert_allclose(summary[f"{alias}_{jr.SEED}"][field], value, atol=1e-10, rtol=0)
    variants = [f"{tag}_{seed}" for tag in ("A", "B") for seed in seeds]
    checks = v6.decision(summary, candidates=variants)["checks"]
    entries = []
    for key in variants:
        failed = [field for field, accepted in checks[key].items() if not accepted]
        entries.append(dict(model=key, passed=8 - len(failed), failed=" ".join(failed), **summary[key]))
    pd.DataFrame(entries).to_csv(v8.RESULT / "seeds.csv", index=False, float_format="%.9f", lineterminator="\n")
    print(pd.DataFrame(entries)[["model", "passed", "failed", "rolling", "sparse", "val_pooled"]])


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
