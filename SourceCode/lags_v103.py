"""Four fixed lags and conditional randomization. Train only."""
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from threadpoolctl import threadpool_limits
from event_v96 import N, HIST, read, panel, valid, degree
from flags_v92 import bins
from sync_v100 import windows
from response_v98 import scoring,interval
OUT=Path("Results/V103")


@njit
def evaluate(lag,tr,i,j,group,n,perms):
    out=np.zeros((len(perms),4))
    for p in range(len(perms)):
        cnt=np.zeros((4,n,2))
        wins=np.zeros((4,n,2))
        for k in range(len(i)):
            x=perms[p,i[k]]
            y=perms[p,j[k]]
            if tr[x]==tr[y]:
                continue
            if tr[x]>tr[y]:
                x,y=y,x
            g=group[k]
            same=lag[x,0]==lag[y,0]
            for h in range(4):
                a=lag[x,h+1]
                if a!=lag[y,h+1]:
                    cnt[h,g,a]+=1
                    wins[h,g,a]+=same
        for h in range(4):
            m0=cnt[h,:,0].sum()
            m1=cnt[h,:,1].sum()
            for g in range(n):
                d0=cnt[h,g,0]
                d1=cnt[h,g,1]
                if d0>0 and d1>0:
                    out[p,h]+=.5*(d0/m0+d1/m1)*(wins[h,g,1]/d1-wins[h,g,0]/d0)
    return out


def inputs(g,z,ind,seed,reps):
    assert "label" not in g
    lim=["up_lag"+str(k) for k in range(5)]
    h=g[valid(g)&(g[lim]>=0).all(axis=1)]
    ids=h.Stk_enc.to_numpy()
    loc=np.full(N,-1)
    loc[ids]=np.arange(len(ids))
    lag=np.ascontiguousarray(h[lim].to_numpy(np.int8))
    tr=h.feature011.to_numpy()
    k=z["k"]
    u,v=k//N,k%N
    take=(loc[u]>=0)&(loc[v]>=0)&(ind[u]==ind[v])
    i,j=loc[u[take]],loc[v[take]]
    group=np.unique(ind[ids[i]],return_inverse=True)[1]
    ix=np.arange(len(ids))[None,:]
    if reps:
        cell=ind[ids]*9+bins(h.feature012.to_numpy(),3)*3+bins(degree(k)[ids],3)
        rng=np.random.default_rng(seed)
        fake=(cell[None,:]+rng.random((reps,len(ids)))).argsort(1)[:,np.argsort(cell,kind="stable").argsort()]
        assert np.all(cell[fake]==cell)
        ix=np.vstack((ix,fake))
    return evaluate(lag,tr,i,j,group,int(group.max()+1),ix)


def run():
    prior=pd.read_csv("Results/V102/daily.csv").drop_duplicates("date_enc").set_index("date_enc")
    ind=np.load(HIST/"industry.npy")
    rows=[]
    for t,g in panel().groupby("date_enc"):
        if t<75:
            continue
        d=inputs(g,read(t),ind[t],1031216+t,99)
        def values(name):
            return prior.loc[t,[name+str(i) for i in range(1,5)]].to_numpy(float)
        np.testing.assert_allclose(d[0],values("edges_within"),atol=1e-12,rtol=0)
        rows.append(dict(date_enc=t,main=d[0].mean(),yesterday=d[0,0],
                         mix=values("edges_mix").mean(),total=values("edges_total").mean(),
                         allpairs=values("all_within").mean(),
                         residual=d[0].mean()-values("all_within").mean(),
                         **{f"null{j}":v for j,v in enumerate(d[1:].mean(1))}))
    f=windows(pd.DataFrame(rows).set_index("date_enc"))
    s=scoring(f,OUT)
    null=s.index.str.startswith("null")
    wins=(s.loc[null,"auc"]<s.loc["main","auc"]).sum()
    lo,hi=interval(f,"main")
    l,h=interval(f,"main","allpairs")
    pd.DataFrame([dict(wins=wins,low=lo,high=hi,diff_low=l,diff_high=h)]).to_csv(OUT/"check.csv",index=False)
    print(s[~null].round(6).to_string(),wins,lo,hi,l,h)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
