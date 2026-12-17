"""Compare V43 with V21 on aligned historical predictions; no Test path."""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from evaluate_v41 import MAIN, ALT, PERIODS, stock_shift
from local_v43 import LAYERS, OUT, CACHE, REPS
from market_evaluation import block_metrics, paired_tests, draws
from pair_market_v24 import aligned

MODELS = (*LAYERS,"learned")
METRICS = ("pooled","sparse12","daily")


def save(rows,stem):
    pd.DataFrame(rows).to_csv(OUT/(stem+".csv"),index=False,float_format="%.12g",lineterminator="\n")


def mechanism(split):
    frame = pd.read_csv(OUT/f"diagnostics_{split}.csv")
    frame["switch_gain"] = frame.switch-frame.market
    frame["reverse"] = 1-frame.trend
    frame["switch_minus_reverse"] = frame.switch-frame.reverse
    rows = []
    periods = ({"rolling":(100,249),"early":(0,99),**{k:PERIODS[k][1:] for k in MAIN}}
               if split=="Train" else {"validation":(250,274)})
    for key,(first,last) in periods.items():
        days = frame[frame.date_enc.between(first,last)]
        weights = draws(last-first+1)/(last-first+1)
        for layer in LAYERS:
            x = days[days.layer==layer].sort_values(["date_enc","shuffle"])
            for name in ["trend","reverse","market","switch","switch_gain","switch_minus_reverse","changed","gap","early_gap",
                         "recent_gap","gap_up","gap_not_up"]:
                a = x[name].to_numpy().reshape(last-first+1,REPS+1)
                real = a[:,0]
                null = a[:,1:]
                diff = (real[:,None]-null).mean(axis=1)
                lo,hi = np.quantile(weights@real,[.025,.975])
                dlo,dhi = np.quantile(weights@diff,[.025,.975])
                rows.append(dict(period=key,layer=layer,metric=name,mean=real.mean(),low=lo,high=hi,
                                 positive_days=(real>0).sum(),null_mean=null.mean(),excess=diff.mean(),
                                 excess_low=dlo,excess_high=dhi,beats=((real[:,None]-null).mean(axis=0)>1e-12).sum()))
    save(rows,"mechanism_"+split)


def read(validation):
    paths = ["Train"]+(["Validation"] if validation else [])
    keys = pd.concat([pd.read_parquet(k+".parquet",columns=["date_enc","Stk_enc","label","sample_id"])
                      for k in paths]).sort_values(["date_enc","Stk_enc"]).reset_index(drop=True)
    assert keys.sample_id.is_unique and not keys.duplicated(["date_enc","Stk_enc"]).any()
    assert keys.label.isin([0,1]).all()
    np.testing.assert_array_equal(keys.date_enc.unique(),np.arange(275 if validation else 250))
    x = np.empty((len(keys),1 if validation else REPS+1,6),dtype=np.float32)
    xx,xy = [],[]
    for t,idx in keys.groupby("date_enc",sort=True).indices.items():
        with np.load(CACHE/f"x{t}.npz") as z:
            np.testing.assert_array_equal(keys.Stk_enc.to_numpy()[idx],z["stk"])
            if t<250:
                xx.append(z["xx"])
                xy.append(z["xy"])
            x[idx] = z["x"][:,:x.shape[1]]
    return keys,x,np.stack(xx),np.stack(xy)


def ridge(xx,xy,origin):
    # Fit using 0..origin-2, with equal weight for each date.
    stop = origin-1
    assert 0<stop<=len(xy) and len(xy)==len(xx)
    m = xx[:stop].mean(axis=0)+np.eye(6)
    return np.linalg.solve(m,xy[:stop].mean(axis=0)[...,None])[...,0]


def shifts(x,idx,coef):
    raw = x.astype(float)@coef
    count = np.bincount(idx)
    scale = np.sqrt(np.bincount(idx,weights=raw**2)/count)
    return raw/scale[idx].clip(1e-12)


def review(key,keys,x,xx,xy,choices):
    origin,first,last = PERIODS[key]
    assert origin<=first and origin<=250
    dates,y,base = aligned(key,origin,first,last,keys)
    idx = dates.astype(int)-first
    sl = slice(keys.date_enc.searchsorted(first),keys.date_enc.searchsorted(last+1))
    np.testing.assert_array_equal(dates,keys.date_enc.to_numpy()[sl])
    count = np.bincount(idx)
    mu = np.bincount(idx,weights=base)/count
    sd = np.sqrt(np.bincount(idx,weights=(base-mu[idx])**2)/count)
    stats,wins,den,_,daily = block_metrics(y,dates,base)
    matrices = {"base":wins}
    coef = ridge(xx,xy,origin)
    row = dict(period=key,last_fit=origin-2,**dict(zip([*LAYERS,*["recent_minus_early_"+k for k in LAYERS]],coef[0])))
    records,null,details = [],[],[]
    for name in choices:
        for r in range(REPS+1 if key in MAIN else 1):
            if name=="learned":
                change = shifts(x[sl,r],idx,coef[r])
            elif name=="analyst_time":
                # Exploratory follow-up only. Not among the four prespecified models.
                change = -x[sl,r,3+LAYERS.index("analyst")].astype(float)
            else:
                change = x[sl,r,LAYERS.index(name)].astype(float)
            score = stock_shift(base,idx,mu,sd,change)
            if r:
                auc = roc_auc_score(y,score)
                null.append(dict(period=key,model=name,shuffle=r,d_pooled=auc-stats["pooled"]))
                continue
            test,matrices[name],pairs,level,new = block_metrics(y,dates,score)
            np.testing.assert_array_equal(pairs,den)
            np.testing.assert_allclose(level,mu,rtol=0,atol=1e-10)
            np.testing.assert_allclose(np.sqrt(np.bincount(idx,weights=(score-level[idx])**2)/count),
                                       sd,rtol=0,atol=1e-10)
            records.append(dict(period=key,model=name,**{k:test[k] for k in METRICS},
                                **{"base_"+k:stats[k] for k in METRICS},
                                **{"d_"+k:test[k]-stats[k] for k in METRICS}))
            for i in range(len(mu)):
                details.append(dict(period=key,model=name,date_enc=first+i,base=daily[i],daily=new[i],
                                    delta=new[i]-daily[i]))
    ci,sim = paired_tests(matrices,den,origin)
    for record in records:
        z = ci[record["model"]]
        record.update(loo_min=z["loo_min"],low=z["ci95"][0],high=z["ci95"][1])
    return records,null,details,row,sim


def summarize(folds,shuffles,sim,models=MODELS):
    data = []
    for name in models:
        df = folds[folds.model==name].set_index("period")
        main = df.loc[MAIN]
        avg = main.mean(numeric_only=True)
        shifted = df.loc[ALT].d_pooled.mean()
        frozen = df.loc["frozen","d_pooled"]
        null = shuffles[shuffles.model==name].groupby("shuffle").d_pooled.mean()
        assert len(null)==REPS
        wins = (main.d_pooled>0).sum()
        beats = (avg.d_pooled>null).sum()
        lo,hi = np.quantile(np.mean([s[name] for s in sim],axis=0),[.025,.975])
        passed = (avg.d_pooled>0 and avg.d_daily>0 and avg.d_sparse12>0 and shifted>0 and
                  frozen>0 and wins>=2 and beats>=23)
        data.append(dict(model=name,passed=passed,**avg.drop(["loo_min","low","high"]).to_dict(),
                         wins=wins,shift=shifted,frozen=frozen,low=lo,high=hi,
                         null_mean=null.mean(),null_max=null.max(),beats=beats))
    return pd.DataFrame(data)


def run(validation):
    choices = MODELS
    if validation:
        summary = pd.read_csv(OUT/"summary.csv")
        choices = summary[summary.passed].model.tolist()
        if not choices:
            raise ValueError("No models qualified for Validation")
    split = "Validation" if validation else "Train"
    mechanism(split)
    keys,x,xx,xy = read(validation)
    folds,null,details,coefs,sim = [],[],[],[],[]
    for period in (["validation"] if validation else MAIN+ALT+["frozen"]):
        f,n,d,coef,s = review(period,keys,x,xx,xy,choices)
        folds.extend(f)
        null.extend(n)
        details.extend(d)
        coefs.append(coef)
        if period in MAIN:
            sim.append(s)
        print(period,"evaluated",flush=True)
    prefix = "val_" if validation else ""
    save(folds,prefix+"folds")
    save(details,prefix+"daily")
    save(coefs,prefix+"coefficients")
    if not validation:
        save(null,"null")
        summary = summarize(pd.DataFrame(folds),pd.DataFrame(null),sim)
        save(summary,"summary")
        print(summary.round(8).to_string(index=False))
    else:
        print(pd.DataFrame(folds).round(8).to_string(index=False))


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--validation",action="store_true")
    with threadpool_limits(limits=1):
        run(ap.parse_args().validation)
