"""Test whether pair exposure counts rather than time alignment carry the signal."""
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from threadpoolctl import threadpool_limits
from event_v96 import read,N,HIST,panel,valid
from lags_v103 import evaluate
from response_v98 import scoring,interval
from sync_v100 import windows
OUT=Path("Results/V106")


@njit
def reshuffle(lag,seed,reps):
    np.random.seed(seed)
    m=len(lag)
    result=np.empty((reps,m,5),np.int8)
    idx=np.empty(m,np.int64)
    for t in range(reps):
        h=lag.copy()
        for cycle in range(2):
            order=np.random.permutation(4)+1
            for r in range(3):
                for s in range(r+1,4):
                    a,b=order[r],order[s]
                    n=0
                    for k in range(m):
                        if h[k,a]!=h[k,b]:
                            idx[n]=k
                            n+=1
                    for k in range(n-1,0,-1):
                        x=idx[k]
                        y=idx[np.random.randint(k+1)]
                        h[x,a],h[y,a]=h[y,a],h[x,a]
                        h[x,b],h[y,b]=h[y,b],h[x,b]
        result[t]=h
    return result


@njit
def many(data,tr,i,j,g,n):
    out=np.zeros(len(data))
    ix=np.arange(len(tr)).reshape(1,-1)
    for k in range(len(data)):
        out[k]=evaluate(data[k],tr,i,j,g,n,ix).mean()
    return out


def pooled(l,h,c,same,grp):
    left=l-c
    right=h-c
    def agg(w):
        return np.bincount(grp,w)
    a,b=agg(left),agg(right)
    valid=(a>0)&(b>0)
    rates=agg(left*same)[valid]/a[valid]-agg(right*same)[valid]/b[valid]
    return .5*(a/a.sum()+b/b.sum())[valid]@rates


def snapshot(g,z,ind,t):
    lim=["up_lag"+str(k) for k in range(5)]
    h=g[valid(g)&(g[lim]>=0).all(axis=1)]
    ids=h.Stk_enc.to_numpy()
    loc=np.full(N,-1)
    loc[ids]=np.arange(len(ids))
    lag=np.ascontiguousarray(h[lim].to_numpy(np.int8))
    tr=h.feature011.to_numpy()
    u,v=z["k"]//N,z["k"]%N
    take=(loc[u]>=0)&(loc[v]>=0)&(ind[u]==ind[v])
    i,j=loc[u[take]],loc[v[take]]
    diff=tr[i]!=tr[j]
    i,j=i[diff],j[diff]
    low=tr[i]<tr[j]
    i,j=np.where(low,i,j),np.where(low,j,i)
    grp=np.unique(ind[ids[i]],return_inverse=True)[1]
    same=lag[i,0]==lag[j,0]
    a,b=lag[i,1:],lag[j,1:]
    l,r=a.sum(1),b.sum(1)
    c=(a*b).sum(1)
    assert np.array_equal((a>b).sum(1),l-c) and np.array_equal((a<b).sum(1),r-c)
    actual=pooled(l,r,c,same,grp)
    simple=pooled(l,r,l*r/4,same,grp)
    fake=reshuffle(lag,1061216+t,99)
    assert (fake.sum(1)==lag.sum(0)).all() and (fake.sum(2)==lag.sum(1)).all()
    assert (fake[:,:,0]==lag[:,0]).all()
    full=np.concatenate((lag[None],lag[:,[0,4,3,2,1]][None],fake),axis=0)
    scores=many(full,tr,i,j,grp,int(grp.max()+1))
    assert abs(scores[0]-scores[1])<1e-12
    return dict(main=scores[0],pooled=actual,counts=simple,residual=scores[0]-simple,
                typical=scores[2:].mean(),**{f"null{j}":v for j,v in enumerate(scores[2:])})


def run():
    ind=np.load(HIST/"industry.npy")
    prior=pd.read_csv("Results/V103/daily.csv").drop_duplicates("date_enc").set_index("date_enc")
    rows=[]
    for t,g in panel().groupby("date_enc"):
        if t<75:
            continue
        r=snapshot(g,read(t),ind[t],t)
        assert abs(r["main"]-prior.at[t,"main"])<1e-12
        rows.append(dict(date_enc=t,**r))
    d=pd.DataFrame(rows).set_index("date_enc")
    f=windows(d)
    s=scoring(f,OUT)
    mask=s.index.str.startswith("null")
    wins=(s.loc[mask,"auc"]<s.loc["main","auc"]).sum()
    lo,hi=interval(f,"main","counts")
    rho=d.loc[100:,"main"].corr(d.loc[100:,"counts"],method="spearman")
    pd.DataFrame([dict(wins=wins,low=lo,high=hi,rho=rho)]).to_csv(OUT/"check.csv",index=False)
    print(s[~mask].round(6).to_string(),wins,lo,hi,rho,s.loc[mask,"auc"].describe())


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
