"""One snapshot at a time. No labels in this module."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit
from threadpoolctl import threadpool_limits
from event_v96 import panel,valid,N
OUT=Path("Results/V109")
LAYERS=["industry","analyst","shareholder"]


@njit
def aggregate(u,v,kind,ok,lag):
    total=np.zeros((3,N,5))
    deg=np.zeros((3,N))
    for i in range(len(u)):
        a,b,k=u[i],v[i],kind[i]
        if ok[a] and ok[b]:
            deg[k,a]+=1
            deg[k,b]+=1
            for j in range(5):
                total[k,a,j]+=lag[b,j]
                total[k,b,j]+=lag[a,j]
    return deg,total


def snapshot(g,rel,t):
    assert "label" not in g and g.date_enc.nunique()==1
    lim=["up_lag"+str(k) for k in range(5)]
    h=g[valid(g)&(g[lim]>=0).all(axis=1)]
    ids=h.Stk_enc.to_numpy()
    y=h[lim].to_numpy(float)
    p=y.mean(0)
    r,o,w,lo,hi,turn,tg=h[["v_ret","v_gap","v_range","v_bounce","v_pullback","feature011","turn_grid"]].to_numpy(float).T
    b=y[:,0]
    eps=1.5e-5
    loc=(lo-hi)/np.maximum(w,eps)
    body=(r-o)/np.maximum(w,eps)
    rich=turn>np.median(turn)
    def diff(x):
        return x[rich].mean()-x[~rich].mean()
    def width(x):
        a,c=np.quantile(x,[.2,.8])
        return c-a
    q1,q2,q3=np.quantile(r,[.2,.5,.8])
    span=np.median(w)
    gap=o>eps
    day=r-o>eps
    strong=(hi<eps)&(w>eps)
    weak=(lo<eps)&(w>eps)
    signed=strong.astype(float)-weak
    breadth=b.mean()
    active=(abs(r)>eps)
    a=np.mean(np.minimum(r[r>eps],np.quantile(r[r>eps],.9)))
    c=np.mean(np.minimum(-r[r< -eps],np.quantile(-r[r< -eps],.9)))
    out=dict(n_valid=len(h),b0=breadth,hist4=p[1:].mean(),vol5=p.std(),ext5=np.mean(abs(p-.5)),
        compression=span/(q3-q1),span=span,width=q3-q1,gap_width=width(o),body_width=width(r-o),
        common=np.sqrt(a*c),asym=(a-c)/(a+c),center=(q3+q1)/(q3-q1),skew=(q3+q1-2*q2)/(q3-q1),
        flat=1-active.mean(),stale=(abs(r-o)<eps).mean(),open_flat=(abs(o)<eps).mean(),
        lock=(strong|weak).mean(),balance=signed.mean(),high_close=strong.mean(),low_close=weak.mean(),
        turn=np.median(tg),turn_disp=width(tg),gap_up=gap.mean(),body_up=day.mean(),
        breadth_move=abs(gap.mean()-breadth),drift=breadth-gap.mean(),
        body=body.mean(),loc=loc.mean(),gap=o.mean(),ret=r.mean(),ret_abs=np.median(abs(r)),
        hot_loc=diff(loc),hot_body=diff(body),hot_up=diff(b),hot_gap=diff(o),hot_end=diff(signed),
        churn=np.mean(gap!=b),accelerate=breadth-p[1],hot_width=diff(w),
        opposite=np.mean(b!=y[:,1]),reversals=np.mean(y[:,1:]!=y[:,:-1]))
    f=rel.read_row_group(int(t),columns=["date_enc","relation","Stk_enc1","Stk_enc2"],use_threads=False)
    assert (f["date_enc"].to_numpy()==t).all()
    cat=f["relation"].combine_chunks()
    kind=np.array([LAYERS.index(s) for s in cat.dictionary.to_pylist()],np.int8)[cat.indices.to_numpy()]
    ok=np.zeros(N,bool)
    ok[ids]=True
    lag=np.zeros((N,5))
    lag[ids]=y
    u,v=[f[k].to_numpy() for k in ["Stk_enc1","Stk_enc2"]]
    deg,total=aggregate(u,v,kind,ok,lag)
    for k,name in enumerate(LAYERS):
        n=deg[k,ids]
        keep=n>0
        nei=total[k,ids]/np.maximum(1,n[:,None])
        z=y-p
        f1=nei-p
        pair=(z*f1*n[:,None]).sum(0)/n.sum()/np.maximum(.0001,p*(1-p))
        local=np.average(f1[keep,0]**2,weights=n[keep])/(p[0]*(1-p[0]))
        pressure=nei[keep,0]-p[0]
        scale=pressure/(np.sqrt(p[0]*(1-p[0])))
        value=dict(sync=pair[0],prior=pair[1:].mean(),change=pair[0]-pair[1:].mean(),
            variance=local,tilt=np.mean(scale*abs(scale)),bias=pressure.mean(),
            majority=np.mean(pressure>0)-.5,central=n@b/n.sum()-breadth,
            late=n@loc/n.sum()-loc.mean(),lag=n@(b-y[:,1])/n.sum()-(breadth-p[1]),
            mix=(np.mean(nei[keep&(b==0),0])-p[0]+np.mean(nei[keep&(b==1),0])-p[0])/2)
        out.update({name+"_"+key:v for key,v in value.items()})
    return out


def inputs(split="Train"):
    assert split in ("Train","Validation")
    rel=pq.ParquetFile("Relation.parquet",read_dictionary=["relation"])
    rows=[]
    for t,g in panel(split).groupby("date_enc"):
        assert (0<=t<=249 if split=="Train" else 250<=t<=274)
        rows.append(dict(date_enc=t,**snapshot(g,rel,t)))
    d=pd.DataFrame(rows).set_index("date_enc")
    s=pd.read_csv("Results/V104/"+split+"_scores.csv",index_col="date_enc")
    assert d.index.equals(s.index)
    d=d.join(s)
    assert np.isfinite(d.to_numpy()).all()
    return d


if __name__=="__main__":
    with threadpool_limits(limits=1):
        x=inputs()
        x.to_csv(OUT/"features.csv")
        print(x.shape,x.n_valid.min(),x.n_valid.max(),x.filter(regex="sync|compression").describe().round(5))
