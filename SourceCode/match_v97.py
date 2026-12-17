"""Matched time contrasts on Train only. No direction labels."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from event_v96 import HIST,read,degree,N
from flags_v92 import sector

OUT=Path("Results/V97")


def run():
    rel=pq.ParquetFile("Relation.parquet",read_dictionary=["relation"])
    group=np.stack([sector(rel,t) for t in range(250)])
    np.save(HIST/"industry.npy",group)
    role=np.load(HIST/"roles.npz")["add_hub"]
    with np.load(HIST/"panel.npz") as z:
        keys=z.files
        data=np.stack([z[k] for k in keys],axis=-1)
    rows=[]
    for t in range(30,240):
        old=read(t-1)
        prior=old["nodes"]
        w=data[t-5:t+6]
        base=data[t-30:t-10,:,0]
        n=np.isfinite(base).sum(0)
        good=(n>=10)&np.isfinite(w[:,:,0]).all(axis=0)
        x=np.zeros((N,3))
        x[prior,0]=rankdata(old["size"])/len(prior)
        x[prior,1]=rankdata(degree(old["k"])[prior])/len(prior)
        x[:,2]=np.nansum(base,axis=0)/np.maximum(n,1)
        idx=prior[good[prior]]
        targets=idx[role[t,idx]]
        controls=idx[~role[t,idx]]
        h,c=[],[]
        for i in targets:
            ids=controls[group[t,controls]==group[t,i]]
            if len(ids)<3:
                continue
            dist=((x[ids]-x[i])**2).sum(axis=1)
            nbr=ids[np.argsort(dist)[:3]]
            h.append(i)
            c.append(nbr)
        assert h
        diff=w[:,h]-w[:,c].mean(axis=2)
        for j,m in enumerate(diff.mean(axis=1)):
            rows.append(dict(t=t,lag=j-5,n=len(h),available=role[t].sum(),**dict(zip(keys,m))))
    d=pd.DataFrame(rows)
    d.to_csv(OUT/"daily.csv",index=False)
    out=[]
    for tag,u in [("all",d),("early",d[d.t<135]),("late",d[d.t>=135])]:
        out.append(u.groupby("lag").mean().assign(period=tag))
    s=pd.concat(out)
    print(s[s.period=="all"].round(5).to_string())
    s.to_csv(OUT/"profile.csv")
    rng=np.random.default_rng(971216)
    ix=((rng.integers(210,size=(4999,42,1))+np.arange(5))%210).reshape(-1,210)
    out=[]
    for k in keys:
        a=d.pivot(index="t",columns="lag",values=k)
        for name,v in [("prev",a[-1]),("today",a[0]),("prev-today",a[-1]-a[0]),("prev-next",a[-1]-a[1]),("next",a[1])]:
            lo,hi=np.quantile(v.to_numpy()[ix].mean(1),[.025,.975])
            out.append(dict(metric=k,contrast=name,mean=v.mean(),low=lo,high=hi,early=v.iloc[:105].mean(),late=v.iloc[105:].mean()))
    ci=pd.DataFrame(out)
    ci.to_csv(OUT/"paired.csv",index=False)
    print(ci[ci.metric.isin(["jump","span","turn","ret"])].round(6).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
