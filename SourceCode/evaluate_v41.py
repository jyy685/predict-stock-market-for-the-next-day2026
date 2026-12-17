"""Paired validation of six prespecified V41 predictions. Run from project root."""
import argparse


import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

import graph_v41 as g
from market_evaluation import block_metrics, draws, paired_tests
from pair_market_v24 import aligned

MARKET = {"core":[0,3],"sync":[1,2,4,5],"both":list(range(6))}
LAG = ["lag_analyst","lag_holder","lag_both"]
METHODS = [*MARKET,*LAG]
METRICS = ["pooled","sparse12","daily"]
MAIN = ["100","150","200"]
ALT = ["offset_75","offset_125","offset_175"]
PERIODS = {**{str(t):(t,t,t+49) for t in (100,150,200)},
           **{f"offset_{t}":(t,t,t+49) for t in (75,125,175)},
           "frozen":(100,150,249),"validation":(250,250,274)}


def save(data,name):
    pd.DataFrame(data).to_csv(g.OUT/(name+".csv"),index=False,float_format="%.10g",lineterminator="\n")


def read(validation):
    splits = ["Train","Validation"] if validation else ["Train"]
    keys = pd.concat([pd.read_parquet(p+".parquet",columns=["date_enc","Stk_enc","label","sample_id","up_lag0"])
                      for p in splits]).sort_values(["date_enc","Stk_enc"]).reset_index(drop=True)
    if keys.sample_id.duplicated().any() or not keys.label.isin([0,1]).all():
        raise ValueError("Unexpected labels or keys")
    size = 275 if validation else 250
    assert np.array_equal(keys.date_enc.unique(),np.arange(size))
    lag = {name:np.zeros((len(keys),g.REPS+1),dtype=np.float32) for name in g.LAYERS}
    ctrl,market,stats = [],[],[]
    for t,ix in keys.groupby("date_enc",sort=True).indices.items():
        day = keys.iloc[ix]
        with np.load(g.CACHE/f"day{t}.npz") as z:
            np.testing.assert_array_equal(day.Stk_enc,z["stk"])
            ctrl.append(z["control"])
            market.append(z["market"])
            for j,kind in enumerate(g.LAYERS):
                dest = z["idx_"+kind]
                x = z["z_"+kind].astype(float)
                y = day.label.to_numpy(float)[dest]
                assert day.up_lag0.to_numpy()[dest].max()==day.up_lag0.to_numpy()[dest].min()==0
                np.testing.assert_allclose(x.mean(axis=0),0,atol=2e-7)
                np.testing.assert_allclose(x.std(axis=0),1,atol=2e-7)
                lag[kind][ix[dest]] = x
                effect = (y-y.mean())@x / len(y)
                sync = market[-1][3*j+1]
                core = market[-1][3*j]
                stats.append(dict(date_enc=t,layer=kind,n=len(ix),eligible=len(y),breadth=ctrl[-1][0],
                                  rate=day.label.mean(),core=core[0],core_null=core[1:].mean(),
                                  moran=sync[0],moran_null=sync[1:].mean(),moran_max=sync[1:].max(),
                                  lag=effect[0],lag_null=effect[1:].mean(),lag_sd=effect[1:].std(),
                                  **{f"lag_{k}":v for k,v in enumerate(effect[1:],1)}))
    return keys, np.stack(ctrl),np.stack(market),lag,pd.DataFrame(stats)


def daily_summary(stats,validation):
    out = []
    for kind in g.LAYERS:
        rows = stats.loc[stats.layer==kind]
        windows = {"train":(0,249),"early":(0,99),"rolling":(100,249),
                   **{p:PERIODS[p][1:] for p in MAIN}}
        if validation:
            windows["validation"] = (250,274)
        for tag,(lo,hi) in windows.items():
            x = rows[rows.date_enc.between(lo,hi)]
            diff = x.moran-x.moran_null
            lag = x.lag-x.lag_null
            weights = draws(len(x))/len(x)
            lo_m,hi_m = np.quantile(weights@diff.to_numpy(),[.025,.975])
            lo_y,hi_y = np.quantile(weights@lag.to_numpy(),[.025,.975])
            lo_raw,hi_raw = np.quantile(weights@x.lag.to_numpy(),[.025,.975])
            out.append(dict(period=tag,layer=kind,days=len(x),eligible=x.eligible.sum(),
                            moran=x.moran.mean(),null_moran=x.moran_null.mean(),moran_gap=diff.mean(),
                            above_max=(x.moran>x.moran_max).sum(),above_mean=(diff>0).sum(),
                            sync_lo=lo_m,sync_hi=hi_m,lag=x.lag.mean(),null_lag=x.lag_null.mean(),
                            lag_gap=lag.mean(),lag_lo=lo_y,lag_hi=hi_y,lag_raw_lo=lo_raw,lag_raw_hi=hi_raw,
                            lag_wins=(lag>0).sum(),lag_beats=(x[[f"lag_{i}" for i in range(1,g.REPS+1)]].mean()
                                                             <x.lag.mean()).sum(),
                            core_rho=spearmanr(x.core,x.rate).statistic,
                            moran_rho=spearmanr(x.moran,x.rate).statistic))
    return pd.DataFrame(out)


def correction(control,graph,rate,origin,days):
    # Control fit and regularization are both frozen before the first forecast day.
    fit = np.arange(origin-1)
    assert fit.max()<=days.min()-2 and fit.max()<=248
    x = np.column_stack([np.ones(len(control)),control])
    b = np.linalg.pinv(x[fit])
    target = rate[fit]-x[fit]@(b@rate[fit])
    z = graph-x@(b@graph[fit])
    z = z/z[fit].std(axis=0).clip(1e-10)
    train = z[fit]
    coef = np.linalg.solve(train.T@train+.5*len(fit)*np.eye(train.shape[1]),train.T@target)
    return np.clip(.2*z[days]@coef/rate[fit].std(),-.12,.12)


def stock_shift(base,pos,mu,sd,adjustment):
    raw = (base-mu[pos])/sd[pos] + .15*adjustment
    count = np.bincount(pos)
    raw -= (np.bincount(pos,weights=raw)/count)[pos]
    scale = np.sqrt(np.bincount(pos,weights=raw**2)/count)
    return mu[pos]+sd[pos]*raw/scale[pos]


def review(period,keys,ctrl,graph,lag,choices):
    origin,first,last = PERIODS[period]
    dates,y,base = aligned(period,origin,first,last,keys)
    days = np.arange(first,last+1)
    idx = dates.astype(int)-first
    rate = keys.groupby("date_enc").label.mean().to_numpy()
    sl = slice(keys.date_enc.searchsorted(first),keys.date_enc.searchsorted(last+1))
    np.testing.assert_array_equal(dates,keys.date_enc.to_numpy()[sl])
    counts = np.bincount(idx)
    mu = np.bincount(idx,weights=base)/counts
    sd = np.sqrt(np.bincount(idx,weights=(base-mu[idx])**2)/counts)
    metrics,ref,denom,_,orig_day = block_metrics(y,dates,base)
    matrices = {"base":ref}
    records,details = [],[]
    for name in choices:
        for r in range((g.REPS+1) if period in MAIN else 1):
            if name in MARKET:
                change = correction(ctrl,graph[:,MARKET[name],r],rate,origin,days)
                score = base+change[idx]
            else:
                if name=="lag_both":
                    direction = .5*(lag["analyst"][sl,r]+lag["holder"][sl,r])
                else:
                    direction = lag[name[4:]][sl,r]
                score = stock_shift(base,idx,mu,sd,direction.astype(float))
            stats,wins,check,level,daily = block_metrics(y,dates,score)
            np.testing.assert_array_equal(denom,check)
            if name in MARKET:
                np.testing.assert_allclose(daily,orig_day,atol=1e-12,rtol=0)
            else:
                np.testing.assert_allclose(level,mu,atol=1e-11,rtol=0)
                new_sd = np.sqrt(np.bincount(idx,weights=(score-mu[idx])**2)/counts)
                np.testing.assert_allclose(new_sd,sd,atol=1e-11,rtol=0)
            records.append(dict(period=period,model=name,shuffle=r,**{k:stats[k] for k in METRICS},
                                **{"base_"+k:metrics[k] for k in METRICS},
                                **{"d_"+k:stats[k]-metrics[k] for k in METRICS}))
            if r==0:
                matrices[name] = wins
                for day,mean,new,before,after in zip(days,mu,level,orig_day,daily):
                    details.append(dict(period=period,model=name,date_enc=day,rate=rate[day],base=mean,
                                        adjusted=new,base_daily=before,daily=after))
    uncertainty,sim = paired_tests(matrices,denom,origin)
    for row in records:
        if row["shuffle"]==0:
            test = uncertainty[row["model"]]
            row.update(loo_min=test["loo_min"],ci_lo=test["ci95"][0],ci_hi=test["ci95"][1])
    return pd.DataFrame(records),details,sim


def summary(table,simulations):
    records = []
    for name in METHODS:
        part = table.loc[table.model==name]
        rank = part.loc[part.period.isin(MAIN)].groupby("shuffle")["d_pooled"].mean()
        actual = part[part.shuffle==0].set_index("period")
        mid = actual.loc[MAIN]
        alt = actual.loc[ALT]
        avg = mid.mean(numeric_only=True)
        beats = int((rank[0]>rank.iloc[1:]).sum())
        wins = int((mid.d_pooled>0).sum())
        low,high = np.quantile(np.mean([s[name] for s in simulations],axis=0),[.025,.975])
        passes = avg.d_pooled>0 and avg.d_sparse12>0 and wins>=2 and alt.d_pooled.mean()>0 and (
            actual.loc["frozen","d_pooled"]>0 and beats>=23 and (name not in LAG or avg.d_daily>0))
        records.append(dict(model=name,passed=passes,**{k:avg[k] for k in avg.index if k not in
                            ["shuffle","loo_min","ci_lo","ci_hi"]},low=low,high=high,wins=wins,
                            shift=alt.d_pooled.mean(),shift12=alt.d_sparse12.mean(),
                            frozen=actual.loc["frozen","d_pooled"],frozen12=actual.loc["frozen","d_sparse12"],
                            null_beaten=beats,null_mean=rank.iloc[1:].mean(),null_max=rank.iloc[1:].max()))
    return pd.DataFrame(records)


def run(validation=False):
    choices = METHODS
    if validation:
        decisions = pd.read_csv(g.OUT/"summary.csv")
        choices = decisions.loc[decisions.passed,"model"].tolist()
        if not choices:
            raise ValueError("No candidates passed the training tests")
    keys,ctrl,graph,lag,stats = read(validation)
    prefix = "val_" if validation else ""
    save(stats,prefix+"day_mechanism")
    desc = daily_summary(stats,validation)
    save(desc,prefix+"mechanism")
    print(desc.query("period in ['train','rolling','validation']").to_string(index=False),flush=True)
    tables,details,simulations = [],[],[]
    for period in (["validation"] if validation else MAIN+ALT+["frozen"]):
        rows,daily,sim = review(period,keys,ctrl,graph,lag,choices)
        tables.append(rows)
        details.extend(daily)
        if period in MAIN:
            simulations.append(sim)
        print(period,"done",flush=True)
    table = pd.concat(tables,ignore_index=True)
    save(table[table.shuffle==0],prefix+"folds")
    save(details,prefix+"daily")
    if not validation:
        save(table[table.shuffle>0],"null")
        final = summary(table,simulations)
        print(final.to_string(index=False))
        save(final,"summary")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation",action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.validation)
