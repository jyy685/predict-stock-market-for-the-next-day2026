"""Oaxaca decomposition of within-industry synchrony contrasts. No fitting."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sync_v100 import windows
from response_v98 import scoring,interval
from event_v96 import N, HIST, read, panel, valid, degree
from flags_v92 import bins
OUT=Path("Results/V102")


def components(a,b,tr,i,j,group):
    diff=(a[i]!=a[j])&(tr[i]!=tr[j])
    low=(a[i]>a[j])==(tr[i]<tr[j])
    same=b[i]==b[j]
    grp=group[i]*2+low
    cnt=np.bincount(grp[diff],minlength=2*N).reshape(-1,2)
    win=np.bincount(grp[diff&same],minlength=2*N).reshape(-1,2)
    y,x=(win/np.maximum(1,cnt)).T
    x=np.where(cnt[:,1]>0,x,y)
    y=np.where(cnt[:,0]>0,y,x)
    q,p=(cnt/cnt.sum(0)).T
    within=(p+q)@(x-y)*.5
    mix=(p-q)@(x+y)*.5
    total=p@x-q@y
    assert abs(within+mix-total)<1e-12
    return within,mix,total


def snapshot(g,z,ind):
    lim=["up_lag"+str(k) for k in range(5)]
    h=g[valid(g)&(g[lim]>=0).all(axis=1)]
    ids=h.Stk_enc.to_numpy()
    loc=np.full(N,-1)
    loc[ids]=np.arange(len(ids))
    lag=h[lim].to_numpy().T
    tr=h.feature011.to_numpy()
    k=z["k"]
    u,v=k//N,k%N
    take=(loc[u]>=0)&(loc[v]>=0)&(ind[u]==ind[v])
    i,j=loc[u[take]],loc[v[take]]
    group=ind[ids]
    order=np.argsort(group)
    comps=np.split(order,np.flatnonzero(np.diff(group[order]))+1)
    m,l=np.hstack([p[np.array(np.triu_indices(len(p),1))] for p in comps if len(p)>1])
    result={}
    for tag,x,y in [("edges",i,j),("all",m,l)]:
        for t in range(1,5):
            values=components(lag[t],lag[0],tr,x,y,group)
            result.update({f"{tag}_{name}{t}":val for name,val in zip(("within","mix","total"),values)})
        for name,z0 in [("size",h.feature012.to_numpy()),("degree",degree(k)[ids]),
                        ("span",h.v_range.to_numpy()),("gap",abs(h.v_gap.to_numpy()))]:
            result[tag+"_"+name]=components(lag[1],lag[0],z0,x,y,group)[0]
    return result


def run():
    ind=np.load(HIST/"industry.npy")
    prior=pd.read_csv("Results/V101/daily.csv").drop_duplicates("date_enc").set_index("date_enc")
    rows=[]
    for t,g in panel().groupby("date_enc"):
        if t<75:
            continue
        r=snapshot(g,read(t),ind[t])
        for label,other in [("edges_total1","main"),("all_total1","allpairs")]:
            assert abs(r[label]-prior.loc[t,other])<1e-12
        rows.append(dict(date_enc=t,**r))
    f=windows(pd.DataFrame(rows).set_index("date_enc"))
    s=scoring(f,OUT)
    lo,hi=interval(f,"edges_within1")
    pd.DataFrame([dict(low=lo,high=hi)]).to_csv(OUT/"ci.csv",index=False)
    print(s.round(5).to_string(),lo,hi)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
