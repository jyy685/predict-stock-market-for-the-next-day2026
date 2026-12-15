"""V17 follow-up. Abstain outside the empirical domain. No validation fitting."""
import os
for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "2"

import json
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

import analogue_v17 as model
import diagnostics_v17 as diag
from evaluate_v17 import summary
from features_v17 import PERIODS, ROLL, VISIBLE, SEED, RESULT, MANIFEST, load, save, v12_scores


def radius(ref, obs):
    """A training-only domain statistic. Never predicts a held-out response from both time directions."""
    d, mid, _ = model.distances(ref, obs, "joint", None)
    history = ref.index.to_numpy()
    out = []
    for i, t in enumerate(obs.index):
        take = []
        admissible = np.abs(history-t)>=6
        for j in np.argsort(d[i],kind="stable"):
            if admissible[j]:
                take.append(j)
                admissible &= abs(history-history[j])>=6
                if len(take)==8:
                    break
        if len(take)<4:
            raise AssertionError("Insufficient support for the historical radius")
        out.append(float(np.median(d[i,take])/mid))
    return np.array(out)


def pooled(y, pred):
    """Batched exact tie-aware Mann-Whitney AUC over row scores."""
    scores = rankdata(pred, axis=1, method="average")
    n = y.sum()
    return (scores @ y - n*(n+1)/2.) / (n*(len(y)-n))


def batch(base, dates, y, shift):
    ids = dates-dates.min()
    out, sparse = [], []
    masks = [np.nonzero(ids%12==p)[0] for p in range(12)]
    for off in range(0,len(shift),8):
        pred = base[None,:] + shift[off:off+8,ids]
        out.extend(pooled(y,pred))
        sparse.extend(np.mean([pooled(y[m],pred[:,m]) for m in masks],axis=0))
    return {"pooled":np.asarray(out), "sparse12":np.asarray(sparse)}


def run(validation=False):
    data,panel = load(validation)
    main = pd.read_csv(RESULT/"folds.csv")
    joint = pd.read_csv(RESULT/"diagnostics.csv").query('model=="joint"')
    curves, results, sims, store, shuffles, densities = [], [], {}, {}, [], []
    for key, (origin, a, b) in PERIODS.items():
        if key=="validation" and not validation:
            continue
        lib = data.loc[:min(origin-2,a-6)]
        ref, obs = lib[VISIBLE], data.loc[a:b,VISIBLE]
        cutoff = np.quantile(radius(ref,ref),.90)
        dist = radius(ref,obs)
        np.testing.assert_allclose(joint.loc[joint.period==key,"median_ratio"],dist,atol=1e-9,rtol=0)
        hard = (dist<=cutoff).astype(float)
        soft = (1.-(dist/cutoff)**2).clip(0.,1.)
        curves.append(pd.DataFrame(dict(date_enc=obs.index, period=key, radius=dist,
                                         threshold=cutoff, hard=hard, soft=soft)))
        densities.append(dict(period=key, cutoff=cutoff, mean_radius=dist.mean(), days=len(dist),
                              outside=int((hard==0.).sum()), avg_weight=soft.mean()))
        base, dates, y, _ = v12_scores(key, data, panel)
        _,evaluate = diag.evaluator(data.loc[a:b],base,dates,y,key)
        yr = lib.rate.to_numpy()
        rng = np.random.default_rng(SEED + origin - 1)
        actual_and_random = np.vstack([yr,*[rng.permutation(yr) for _ in range(model.NULL_DRAWS)]])
        for k, tag in [(8,"V12+today"),(10,"V12+today_k10")]:
            w = model.neighbours(ref,obs,"today",k,None)[0]
            vals = model.nearest_rates("today", w, None, None, actual_and_random)
            shifts = model.displacement(vals,yr.mean())
            for name, g in [("hard",hard),("soft",soft)]:
                variant = tag+"_"+name
                metrics, draws = evaluate(variant, "shift", shifts[0]*g)
                results.append(metrics)
                if key in ROLL:
                    sims[key,variant] = draws
            if key not in ROLL:
                continue
            pred = batch(base, dates, y, shifts)
            for metric, v in pred.items():
                selected = main[(main.period==key)&(main.model==tag)].iloc[0]
                np.testing.assert_allclose(v[0],selected[metric],rtol=0,atol=1e-9)
                baseline = main[(main.period==key)&(main.model=="V12")].iloc[0]
                delta = v-baseline[metric]
                store[key,tag,metric] = delta
                shuffles.append(diag.null_summary(key,tag,"shuffle_delta",metric,delta))
            print(key, tag, "paired shuffles verified",flush=True)
    for tag in ("V12+today","V12+today_k10"):
        for metric in ("pooled","sparse12"):
            delta = np.mean([store[key,tag,metric] for key in ROLL],axis=0)
            shuffles.append(diag.null_summary("rolling",tag,"shuffle_delta",metric,delta))
    folds = pd.DataFrame(results)
    aggregate = summary(folds,sims)
    save(pd.DataFrame(shuffles),"paired_null.csv")
    save(pd.DataFrame(densities),"support.csv")
    save(pd.concat(curves,ignore_index=True),"support_days.csv")
    save(folds,"support_folds.csv")
    save(aggregate,"support_summary.csv")
    record = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if record["validation"]!=validation:
        raise ValueError("Use consistent reporting flags")
    record["support_after_validation"] = json.loads(aggregate.to_json(orient="records",double_precision=12))
    record["supplemental_comparisons"] = len(aggregate)
    protocol = RESULT/"support_protocol.md"
    record["sha256"][protocol.as_posix()] = sha256(protocol.read_bytes()).hexdigest()
    MANIFEST.write_text(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    print(pd.DataFrame(densities).round(6).to_string(index=False))
    print(aggregate.round(6).to_string(index=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation",action="store_true")
    options = parser.parse_args()
    with threadpool_limits(limits=2):
        run(options.validation)
