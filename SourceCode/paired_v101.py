"""Exact reduction and same-industry negative controls for V100."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sync_v100 import windows
from response_v98 import scoring,interval
from event_v96 import N, HIST, read, panel, valid, degree
from flags_v92 import bins
OUT=Path("Results/V101")


def stats(a,b,tr,i,j,only=False):
    diff=(a[i]!=a[j])&(tr[i]!=tr[j])
    low=(a[i]>a[j])==(tr[i]<tr[j])
    same=b[i]==b[j]
    def gap(y):
        return y[diff&low].mean()-y[diff&~low].mean()
    s=gap(same)
    if only:
        return s
    return s,gap(same&(b[i]==1)),gap(same&(b[i]==0))


def snapshot(g,z,ind,t):
    h=g[valid(g)&(g[["up_lag"+str(k) for k in range(5)]]>=0).all(axis=1)]
    ids=h.Stk_enc.to_numpy()
    n=len(ids)
    loc=np.full(N,-1)
    loc[ids]=np.arange(n)
    a,b,tr,sz=[h[k].to_numpy() for k in ("up_lag1","up_lag0","feature011","feature012")]
    k=z["k"]
    u,v=k//N,k%N
    take=(loc[u]>=0)&(loc[v]>=0)&(ind[u]==ind[v])
    i,j=loc[u[take]],loc[v[take]]
    main,up,down=stats(a,b,tr,i,j)
    assert abs(main-up-down)<1e-12
    order=np.argsort(ind[ids])
    comps=np.split(order,np.flatnonzero(np.diff(ind[ids][order]))+1)
    m,l=np.hstack([p[np.array(np.triu_indices(len(p),1))] for p in comps if len(p)>1])
    def encode(x,y):
        return np.minimum(x,y)*N+np.maximum(x,y)
    empty=~np.isin(encode(m,l),encode(i,j),assume_unique=True,kind="sort")
    assert len(i)==(~empty).sum()
    unlinked=stats(a,b,tr,m[empty],l[empty],True)
    allpairs=stats(a,b,tr,m,l,True)
    result=dict(main=main,up=up,down=down,unlinked=unlinked,allpairs=allpairs,residual=main-unlinked,
                turn_up=tr[b==1].mean()-tr[b==0].mean(),breadth=b.mean(),prior=a.mean())
    d=degree(k)[ids]
    cell=ind[ids]*9+bins(sz,3)*3+bins(d,3)
    rng=np.random.default_rng(1011216+t)
    ix=(cell[None,:]+rng.random((99,n))).argsort(1)[:,np.argsort(cell,kind="stable").argsort()]
    assert (cell[ix]==cell).all()
    for j0 in range(0,99,11):
        x,y=ix[j0:j0+11,i],ix[j0:j0+11,j]
        diff=(a[x]!=a[y])&(tr[x]!=tr[y])
        low=(a[x]>a[y])==(tr[x]<tr[y])
        same=b[x]==b[y]
        def cond(m):
            return (same&m).sum(1)/m.sum(1)
        s=cond(diff&low)-cond(diff&~low)
        result.update({f"null{j0+q}":v for q,v in enumerate(s)})
    return result


def run():
    ind=np.load(HIST/"industry.npy")
    prior=pd.read_csv("Results/V100/inputs.csv",index_col="date_enc")
    rows=[]
    for t,g in panel().groupby("date_enc"):
        if t<75:
            continue
        r=snapshot(g,read(t),ind[t],t)
        assert abs(r["main"]+prior.loc[t,"within"])<1e-12
        rows.append(dict(date_enc=t,**r))
    f=windows(pd.DataFrame(rows).set_index("date_enc"))
    s=scoring(f,OUT)
    null=s.index.str.startswith("null")
    wins=(s.loc[null,"auc"]<s.loc["main","auc"]).sum()
    lo,hi=interval(f,"main")
    l,h=interval(f,"main","unlinked")
    pd.DataFrame([dict(wins=wins,low=lo,high=hi,diff_low=l,diff_high=h)]).to_csv(OUT/"check.csv",index=False)
    print(s[~null].round(6).to_string(),wins,lo,hi,l,h)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
