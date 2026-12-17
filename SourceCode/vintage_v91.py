"""Use only the first two snapshots of a valuation regime to freeze quality scores."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from latent_v90 import inputs
from retrieval_v65 import metrics
OUT=Path("Results/V91")
PERIODS=[(2,39),(40,78),(79,117),(244,249)]


def profile(start):
    first,r,_=inputs(start)
    h=first[["feature341","feature075","feature192","feature269","feature008","feature010"]]
    h=h[(h!=0).all(axis=1)].copy()
    h["group"]=pd.qcut(h.feature341,5,labels=False)*3+pd.qcut(h.feature269,3,labels=False)
    h["profit"]=r.earn_equity.reindex(h.index).fillna(0)
    h["flow"]=r.cash_equity.reindex(h.index).fillna(0)
    def pct(k):
        g=h.groupby("group")[k]
        return (g.rank(method="average")-.5)/g.transform("size")
    out=pd.DataFrame(index=h.index)
    out["old"]=(pct("feature075")+pct("feature192"))/2
    out["new"]=(pct("profit")+pct("flow"))/2
    out["profit"]=pct("profit")-pct("feature075")
    out["cash"]=pct("flow")-pct("feature192")
    out["joint"]=out.new-out.old
    out["present"]=((h.profit>0).astype(float)+(h.flow>0).astype(float))/2
    assert np.isfinite(out.to_numpy()).all()
    rng=np.random.default_rng(911216+start)
    z=out.joint.to_numpy()
    null=np.empty((len(z),99))
    for ids in h.groupby("group").indices.values():
        null[ids]=z[ids][rng.random((len(ids),99)).argsort(axis=0)]
    return pd.concat([out,pd.DataFrame(null,columns=["null"+str(k) for k in range(99)],index=h.index)],axis=1)


def run():
    results,obs=[],[]
    profiles={i:profile(i) for i in [0,242]}
    for start,profile_scores in profiles.items():
        profile_scores.iloc[:,:6].to_csv(OUT/f"profile_{start}.csv")
    for a,b in PERIODS:
        start=0 if a<118 else 242
        prof=profiles[start]
        assert start+1<a and (b<=117 or a>=244)
        raw=pd.read_parquet("Train.parquet",columns=["date_enc","Stk_enc","label","up_lag0"],
                           filters=[("date_enc",">=",a),("date_enc","<=",b)])
        y=raw.groupby("date_enc").label.agg(["sum","size"])
        auc,spread,lead=[],[],[]
        for date,g in raw.groupby("date_enc"):
            h=g[g.Stk_enc.isin(prof.index)&(g.up_lag0>=0)]
            s=prof.loc[h.Stk_enc].to_numpy()
            target=h.label.to_numpy(float)
            current=h.up_lag0.to_numpy(float)
            ranks=rankdata(s,axis=0)
            n=len(h)
            pos=target.sum()
            auc.append((target@ranks-pos*(pos+1)/2)/(pos*(n-pos)))
            hi=ranks>2*n/3
            lo=ranks<=n/3
            assert min(hi.sum(0).min(),lo.sum(0).min())>0
            def diff(u):
                return (u@hi)/hi.sum(0)-(u@lo)/lo.sum(0)
            spread.append(diff(target))
            lead.append(diff(current))
            for j,k in enumerate(prof.columns[:6]):
                obs.append(dict(date_enc=date,start=a,name=k,n=n,daily=auc[-1][j],spread=spread[-1][j],lead=lead[-1][j]))
        for j,k in enumerate(prof):
            sc=np.asarray(lead)[:,j]
            # The last six dates do not support any 12-day comparisons.
            if len(y)>12:
                market=metrics(sc,y["sum"].to_numpy(),y["size"].to_numpy())["auc"]
            else:
                den=np.outer(y["sum"],y["size"]-y["sum"])
                market=(((sc[:,None]>sc[None,:])+.5*(sc[:,None]==sc[None,:]))*den).sum()/den.sum()
            results.append(dict(start=a,name=k,daily=np.mean(auc,axis=0)[j],
                                spread=np.mean(spread,axis=0)[j],market=market))
    f=pd.DataFrame(results)
    f.to_csv(OUT/"folds.csv",index=False)
    d=pd.DataFrame(obs)
    d.to_csv(OUT/"daily.csv",index=False)
    s=f[f.start<244].groupby("name")[["daily","spread","market"]].mean()
    for k in ["daily","spread","market"]:
        s["beats_"+k]=(s[k].to_numpy()[:,None]>s.loc[s.index.str.startswith("null"),k].to_numpy()).sum(1)
    s.to_csv(OUT/"summary.csv")
    print(s[~s.index.str.startswith("null")].round(6).to_string())
    print(f[f.name=="joint"].round(6).to_string(index=False))
    rng=np.random.default_rng(911216)
    v=d[(d.name=="joint")&(d.date_enc<118)]
    ix=((rng.integers(len(v),size=(3000,24,1))+np.arange(5))%len(v)).reshape(3000,-1)[:,:len(v)]
    checks=[]
    for k in ["daily","spread"]:
        lo,hi=np.quantile(v[k].to_numpy()[ix].mean(1),[.025,.975])
        checks.append(dict(metric=k,avg=v[k].mean(),low=lo,high=hi))
    print(checks)
    pd.DataFrame(checks).to_csv(OUT/"block.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
