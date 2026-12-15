"""Historical-only V17 evaluation. The --validation flag adds an isolated reporting period."""
import os
for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "2"

import argparse
import sys
from importlib.metadata import version
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import analogue_v17 as a17
import diagnostics_v17 as diag
from features_v17 import RESULT, CACHE, MANIFEST, SEED, PERIODS, ROLL, load, VISIBLE, v12_scores, save


def summary(folds, sims):
    result = []
    for name, g in folds.groupby("model",sort=False):
        f = g.set_index("period")
        p = f.loc[list(ROLL)]
        frozen = f.loc["frozen"]
        low, high = np.quantile(np.mean([sims[k,name] for k in ROLL],axis=0),[.025,.975])
        r = dict(model=name, family=f.family.iloc[0],
                 **{k:p[k].mean() for k in diag.KEYS},
                 **{"delta_"+k:p["delta_"+k].mean() for k in diag.KEYS},
                 wins=int((p.delta_pooled>1e-12).sum()), sparse_wins=int((p.delta_sparse12>1e-12).sum()),
                 worst=p.delta_pooled.min(), worst_sparse=p.delta_sparse12.min(),
                 four=p.four.mean(), share_four=p.share_four.mean(),
                 low=low, high=high, loo_min=(p.loo_min-p.delta_pooled).min()/3.+p.delta_pooled.mean(),
                 loo_max=(p.loo_max-p.delta_pooled).max()/3.+p.delta_pooled.mean(),
                 frozen=frozen.pooled, frozen_sparse12=frozen.sparse12,
                 frozen_delta=frozen.delta_pooled, frozen_delta12=frozen.delta_sparse12)
        r["train_screen"] = bool(min(r["delta_pooled"],r["delta_sparse12"],r["four"],r["frozen_delta12"])>0
                                 and min(r["wins"],r["sparse_wins"])>=2)
        if "validation" in f.index:
            v = f.loc["validation"]
            r.update(validation=v.pooled, validation_sparse12=v.sparse12,
                     validation_delta=v.delta_pooled, validation_delta12=v.delta_sparse12,
                     screen=bool(r["train_screen"] and v.delta_pooled>0))
        result.append(r)
    return pd.DataFrame(result)


def evaluate(validation=False):
    data, panel = load(validation)
    sims, folds, nulls, random_roll, details = {}, [], [], {}, []
    tables = {k:[] for k in ("diagnostics","neighbours","daily","probabilities","pairs","bins","curves")}
    for key, (origin, start, end) in PERIODS.items():
        if key=="validation" and not validation:
            continue
        train = data.loc[:origin-2]
        future = data.loc[start:end]
        obs = future[VISIBLE].copy()
        scores, effects, prob, meta, support, neigh, ctrl = a17.forecast(train,obs,origin)
        follow, mods, curve = diag.pressure(train,obs,origin,scores["today"])
        scores.update(follow)
        effects.update(mods)
        # Log continuous forecasts before attaching observed outcomes for scoring.
        daily = pd.DataFrame(dict(date_enc=obs.index, **scores,
                                  **{"shift_"+n:s for n,s in effects.items()}))
        base, dates, y, market = v12_scores(key,data,panel)
        daily["market"] = market
        daily["actual"] = future.rate.to_numpy()
        daily["breadth"] = obs.breadth.to_numpy()
        actual = (future.rate.to_numpy()>.5)==(obs.breadth.to_numpy()>.5)
        prob["observed"] = actual.astype(int)
        meta.update(period=key, first=start, last=end,
                    brier_constant=np.mean((prob.q_constant-actual)**2),
                    brier_logit=np.mean((prob.q_logit-actual)**2),
                    brier_mirror=np.mean((prob.q_mirror-actual)**2),
                    hit_logit=np.mean((prob.q_logit>.5)==actual),
                    hit_mirror=np.mean((prob.q_mirror>.5)==actual),
                    brier_half=.25, rate_continued=actual.mean(),
                    single_class_days=int(((future.positives==0)|(future.positives==future.n)).sum()))
        details.append(meta)
        for name, table in [("diagnostics",support),("neighbours",neigh),("daily",daily),
                            ("probabilities",prob),("pairs",diag.matches(future)),
                            ("bins",diag.binned(train,future)),("curves",curve)]:
            tables[name].append(table.assign(period=key))
        pairs,evaluate_model = diag.evaluator(future,base,dates,y,key)
        trial = [("V12","reference",None)]
        trial += [(n,"standalone",s) for n,s in scores.items()]
        trial += [("V12+"+n,"shift",s) for n,s in effects.items()]
        market_rows = {}
        for name, family, values in trial:
            row, sim = evaluate_model(name,family,values)
            folds.append(row)
            if key in ROLL:
                sims[key,name] = sim
            if family=="standalone":
                market_rows[name] = row
        tests, archive = diag.null_test(scores,ctrl,pairs,key,market_rows)
        nulls.extend(tests)
        if key in ROLL:
            random_roll[key] = archive
        print(key, "complete", flush=True)
    for name,metric in random_roll[ROLL[0]]:
        avg = np.mean([random_roll[key][name,metric] for key in ROLL],axis=0)
        nulls.append(diag.null_summary("rolling", name, "shuffle", metric, avg))
    folds = pd.DataFrame(folds)
    aggregate = summary(folds,sims)
    save(folds,"folds.csv")
    save(aggregate,"summary.csv")
    save(pd.DataFrame(nulls),"nulls.csv")
    save(pd.DataFrame(details),"fit.csv")
    for name, rows in tables.items():
        save(pd.concat(rows,ignore_index=True), name+".csv")
    cols = ["model","pooled","sparse12","delta_pooled","delta_sparse12","frozen_delta12","train_screen"]
    if validation:
        cols += ["validation","validation_delta","screen"]
    print(aggregate[cols].round(6).to_string(index=False))
    files = [*sorted(Path("SourceCode").glob("*_v17.py")),RESULT/"protocol.md",RESULT/"followup.md"]
    packages = {name:version(name) for name in ("numpy","pandas","scipy","pyarrow","scikit-learn",
                                             "threadpoolctl","matplotlib","lightgbm")}
    output = dict(seed=SEED, validation=validation, periods=details, historical_comparisons=len(aggregate),
                  python=sys.version.split()[0], packages=packages,
                  daily_sha256=sha256((CACHE/"daily.csv").read_bytes()).hexdigest(),
                  controls=a17.NULL_DRAWS, combined_hypotheses=list(a17.PRIMARY),
                  no_external_data=True, generated_by="SourceCode/evaluate_v17.py",
                  sha256={str(f.as_posix()):sha256(f.read_bytes()).hexdigest() for f in files},
                  rows=int(len(panel)), summary=json.loads(aggregate.to_json(orient="records",double_precision=12)))
    MANIFEST.parent.mkdir(exist_ok=True)
    MANIFEST.write_text(json.dumps(output,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    return aggregate


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation",action="store_true",help="Report the historical Validation period separately")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        evaluate(args.validation)
