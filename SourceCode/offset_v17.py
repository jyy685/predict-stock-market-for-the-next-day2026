"""V17. Train-only offset windows and paired placebo checks for 10-neighbour abstention."""
import os
for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "2"

import json
from hashlib import sha256
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from width_v13 import daily_input

import analogue_v17 as model
import diagnostics_v17 as diag
import market_evaluation as ev
from support_v17 import radius, batch
from features_v17 import SEED, RESULT, MANIFEST, VISIBLE, ROLL, load, v12_scores, save

OFFSETS = (75,125,175)
FOCUS = "V12+today_k10_hard"


def offset_input(origin, data, panel):
    if origin not in OFFSETS:
        raise ValueError("Only complete in-Train offset windows")
    src = pd.read_parquet(f"outputs/v10/offset_{origin}.parquet")
    if src.sample_id.duplicated().any() or len(src)!=int(data.loc[origin:origin+49,"n"].sum()):
        raise ValueError("Mismatched offset keys")
    raw = panel.loc[src.sample_id]
    with np.load(f"outputs/v13/offset_{origin}.npz") as f:
        for name, col in (("labels","label"),("dates","date_enc")):
            np.testing.assert_array_equal(f[name],src[col])
            np.testing.assert_array_equal(raw[col],src[col])
        _, score = daily_input(f["dates"],src.v6c_trend.to_numpy(),f["up"],f["down"],
                               data.loc[origin:origin+49,"breadth"])
    return score,src.date_enc.to_numpy(),src.label.to_numpy()


def random_rates(w, yr, seed):
    """Draw non-overlapping histories with the same weight spectrum for each prediction."""
    rng = np.random.default_rng(seed)
    forecasts = np.full((model.NULL_DRAWS,len(w)),yr.mean())
    for i,weights in enumerate(w):
        wt = np.sort(weights[weights>0])[::-1]
        if not len(wt):
            continue
        count = len(wt)
        order = rng.random((model.NULL_DRAWS,len(yr))).argsort(axis=1)
        for j,seq in enumerate(order):
            eligible = np.ones(len(yr),bool)
            selected = []
            for t in seq:
                if not eligible[t]:
                    continue
                selected.append(t)
                if len(selected)==count:
                    break
                eligible[max(0,t-5):t+6] = False
            if len(selected)>=4:
                sub = wt[:len(selected)]
                forecasts[j,i] = sub @ yr[selected] / sub.sum()
    return forecasts


def spacing(key, base, y, dates, changes):
    """Explain a divergence between a fixed grid and all sparse four-day combinations."""
    _, old, pairs, _, _ = ev.block_metrics(y, dates, base)
    _, new, _, _, _ = ev.block_metrics(y, dates, base+changes[dates-dates.min()])
    diff = new-old
    n = np.arange(len(pairs))
    gap = np.abs(n[:,None]-n[None,:])
    rows = []
    for stride in range(6,17):
        rows.append(dict(period=key,group="phase",interval=stride,
                         delta=diag.sparse(pairs,diff,stride)))
    for tag, mask in (("under12",(gap>0)&(gap<12)), ("all12plus",gap>=12),
                      ("multiple12",(gap>0)&(gap%12==0)), ("other12plus",(gap>=12)&(gap%12!=0))):
        rows.append(dict(period=key,group=tag,interval=0, date_pairs=int(np.triu(mask,1).sum()),
                         delta=diff[mask].sum()/pairs[mask].sum(),
                         contribution=diff[mask].sum()/pairs.sum()))
    return rows


def run():
    data,panel = load(False,save_cache=False)
    shifts = pd.read_csv(RESULT/"support_folds.csv")
    rows, controls, all_null, grid = [], [], {}, []
    for origin in [*OFFSETS,*map(int,ROLL)]:
        extra = origin in OFFSETS
        key = f"offset_{origin}" if extra else str(origin)
        future = data.loc[origin:origin+49]
        obs = future[VISIBLE]
        ref = data.loc[:origin-6,VISIBLE]
        yr = data.loc[:origin-6,"rate"].to_numpy()
        cutoff = np.quantile(radius(ref,ref),.90)
        dist = radius(ref,obs)
        hard = (dist<=cutoff).astype(float)
        soft = np.maximum(0., 1.-(dist/cutoff)**2)
        if extra:
            base,dates,y = offset_input(origin,data,panel)
        else:
            base,dates,y,_ = v12_scores(key,data,panel)
        _,evaluate = diag.evaluator(future,base,dates,y,key)
        bm = evaluate("V12","reference",None)[0]
        if extra:
            rows.append(bm)
        for count,tag in [(8,"V12+today"),(10,"V12+today_k10")]:
            w = model.neighbours(ref,obs,"today",count,None)[0]
            pred = model.nearest_rates("today",w,None,None,yr)[0]
            change = model.displacement(pred,yr.mean())
            if extra:
                for suffix,g in [("",1.),("_hard",hard),("_soft",soft)]:
                    metrics = evaluate(tag+suffix,"shift",change*g)[0]
                    rows.append(metrics)
            if count!=10:
                continue
            grid.extend(spacing(key,base,y,dates,change*hard))
            rng = np.random.default_rng(SEED+origin-1)
            shuffled = np.array([rng.permutation(yr) for _ in range(model.NULL_DRAWS)])
            random = random_rates(w,yr,SEED+origin+101)
            noise = model.nearest_rates("today",w,None,None,shuffled)
            observed = next(r for r in rows if r["period"]==key and r["model"]==FOCUS) if extra else (
                shifts[(shifts.period==key)&(shifts.model==FOCUS)].iloc[0])
            matrix = model.displacement(np.vstack([pred,noise,random]),yr.mean())*hard[None,:]
            auc = batch(base,dates,y,matrix)
            for metric,values in auc.items():
                np.testing.assert_allclose(values[0],observed[metric],atol=1e-9,rtol=0)
                fake1, fake2 = np.split(values[1:],2)
                for method,null in [("shuffle",fake1),("random",fake2)]:
                    v = np.r_[values[0],null]-bm[metric]
                    controls.append(diag.null_summary(key,FOCUS,method,metric,v))
                    all_null[key,method,metric] = v
        print(key,"offset and paired placebos checked",flush=True)
    for panel_name,keys in [("rolling",ROLL),("offset", [f"offset_{k}" for k in OFFSETS])]:
        for method in ("shuffle","random"):
            for metric in ("pooled","sparse12"):
                avg = np.mean([all_null[k,method,metric] for k in keys],axis=0)
                controls.append(diag.null_summary(panel_name,FOCUS,method,metric,avg))
    folds = pd.DataFrame(rows)
    summary = folds.groupby("model",sort=False)[[*diag.KEYS,"delta_pooled","delta_sparse12","four",
                                                    "share_four"]].mean().reset_index()
    gaps = pd.DataFrame(grid)
    for key,g in gaps.groupby("period"):
        query = (g.group=="phase")&(g.interval==12)
        np.testing.assert_allclose(g.loc[query,"delta"].iloc[0],all_null[key,"shuffle","sparse12"][0],
                                   rtol=0,atol=1e-10)
    save(gaps,"spacing.csv")
    save(folds,"offset_folds.csv")
    save(summary,"offset_summary.csv")
    save(pd.DataFrame(controls),"offset_placebos.csv")
    record = json.loads(MANIFEST.read_text(encoding="utf-8"))
    record["offset_stress"] = json.loads(summary.to_json(orient="records",double_precision=12))
    protocol = RESULT/"offset_protocol.md"
    record["sha256"][protocol.as_posix()] = sha256(protocol.read_bytes()).hexdigest()
    MANIFEST.write_text(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    print(summary.round(6).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=2):
        run()
