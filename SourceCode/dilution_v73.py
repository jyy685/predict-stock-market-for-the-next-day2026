"""Retrospective event dilution and sparse-date stress test."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import event_v72 as e
from market_evaluation import block_metrics,quadratic,paired_tests
from stress_v14 import sample_dates
from pair_market_v24 import aligned
OUT=Path("Results/V73")


def run():
    tr,x=e.panel("Train")
    va,xv=e.panel("Validation")
    keys=pd.concat([tr,va],ignore_index=True)
    flags=e.events(pd.concat([x,xv],ignore_index=True),.1)
    pct=pd.Series(flags.any(1)).groupby(keys.date_enc).mean()
    d54=pd.read_csv("Results/V54/daily.csv")
    val54=pd.read_csv("Results/V66/validation_daily.csv").assign(period="validation")
    alt=pd.concat([d54,val54]).set_index(["period","date_enc"]).direct
    check=pd.read_csv("Results/V72/folds.csv").set_index(["period","name"])
    rows,days,stress=[],[],[]
    paired,split=[],[]
    windows={k:e.TRAIN[k] for k in e.PRIMARY+e.SHIFTS+["frozen"]}
    windows.update(validation=(250,250,274),early=(50,50,274))
    for tag,(origin,a,b) in windows.items():
        fit=keys.date_enc<origin-1
        assert keys[fit].date_enc.max()<=248
        beta=e.fit(keys[fit],flags[fit])
        query=flags[keys.date_enc.between(a,b)]
        date,y,base=aligned(tag,origin,a,b,keys)
        p0,high=np.quantile(pct.loc[:origin-2],[.5,.95])
        p=pct.loc[a:b]
        w=(p0/p.clip(lower=1e-9)).clip(upper=1.)
        days.append(pd.DataFrame(dict(rate=p,p0=p0,high=high,w=w,period=tag)))
        wt=w.loc[date].to_numpy()
        event=query@beta
        scores=e.forecast(date,base,event,query,event,query)
        scores.pop("standalone")
        scores.pop("control")
        scores["adaptive"]=wt*scores["replace"]+(1-wt)*scores["rank"]
        if tag!="early":
            scores["direct"]=alt.loc[tag].loc[date].to_numpy()
            scores["direct_event"]=scores["direct"]+event
        wins,stats={},{}
        for name,s in scores.items():
            stats[name],wins[name],pairs,_,_=block_metrics(y,date,s)
            if tag!="early" and name in ["rank","replace","base"]:
                np.testing.assert_allclose(stats[name]["pooled"],check.loc[(tag,name),"pooled"],atol=1e-12,rtol=0)
        ci,sim=paired_tests({k:wins[k] for k in ("base","replace","rank","adaptive")},pairs,origin)
        if tag in e.PRIMARY or tag=="validation":
            paired.append(sim["adaptive"])
        hot=p.to_numpy()>high
        mask=hot[:,None]|hot[None,:]
        for k in scores:
            ref="direct" if k.startswith("direct") else "base"
            d=wins[k]-wins[ref]
            rows.append(dict(period=tag,name=k,n=len(hot),high=hot.sum(),pooled=stats[k]["pooled"],
                             gain=d.sum()/pairs.sum(),high_gain=d[mask].sum()/pairs.sum(),
                             normal_gain=d[~mask].sum()/pairs.sum(),
                             daily_gain=stats[k]["daily"]-stats[ref]["daily"],
                             fixed_gain=stats[k]["sparse12"]-stats[ref]["sparse12"],
                             loo=ci[k]["loo_fraction"] if k in ci else np.nan))
        if tag=="early":
            rng=np.random.default_rng(20261215+321)
            for days_count,n in [(200,16),(225,18)]:
                ids,part1,part2=sample_dates(rng,days_count,n,5000,5)
                groups=np.zeros((len(ids),len(p)))
                groups[np.arange(len(ids))[:,None],ids]=1
                den=quadratic(groups,pairs)
                baseline=quadratic(groups,wins["base"])/den
                if n==18:
                    for sub in (part1,part2):
                        g=np.zeros_like(groups)
                        g[np.arange(len(sub))[:,None],sub]=1
                        dx=quadratic(g,wins["adaptive"]-wins["base"])/quadratic(g,pairs)
                        split.append(dict(dates=sub.shape[1],mean=dx.mean(),win=np.mean(dx>0),
                                          q05=np.quantile(dx,.05),q95=np.quantile(dx,.95)))
                for k in scores:
                    cur=quadratic(groups,wins[k])/den
                    diff=cur-baseline
                    for idx in [0,-1]:
                        ix=np.isin(date,50+ids[idx])
                        np.testing.assert_allclose(cur[idx],roc_auc_score(y[ix],scores[k][ix]),atol=1e-12,rtol=0)
                    stress.append(dict(days=n,name=k,auc=cur.mean(),gain=diff.mean(),win=np.mean(diff>0),
                                       q05=np.quantile(diff,.05),q95=np.quantile(diff,.95)))
    pd.DataFrame(split).to_csv(OUT/"subset.csv",index=False)
    pd.DataFrame([dict(group=k,low=np.quantile(x,.025),high=np.quantile(x,.975))
                  for k,x in [("main",np.mean(paired[:3],axis=0)),("validation",paired[3])]]).to_csv(
                      OUT/"paired.csv",index=False)
    f=pd.DataFrame(rows)
    f.to_csv(OUT/"folds.csv",index=False)
    pd.concat(days).to_csv(OUT/"rates.csv")
    summary=pd.concat([f[f.period.isin(tags)].groupby("name").mean(numeric_only=True).assign(block=name)
                       for tags,name in [(e.PRIMARY,"main"),(e.SHIFTS,"shift"),(["frozen"],"frozen"),
                                         (["validation"],"validation")]])
    summary.to_csv(OUT/"summary.csv")
    print(summary[summary.block.isin(["main","validation"])].round(6).to_string())
    stress=pd.DataFrame(stress)
    print(stress.round(6).to_string(index=False))
    stress.to_csv(OUT/"stress.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
