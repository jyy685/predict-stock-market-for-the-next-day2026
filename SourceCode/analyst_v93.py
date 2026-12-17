"""Cross-fit sector response to shifts in common analyst coverage."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from frozen_v84 import CACHE,N,degree
from flags_v92 import sector
from review_v24 import TRAIN,PRIMARY,SHIFTS
from retrieval_v65 import metrics
OUT=Path("Results/V93")


def evaluate(ref,old,t,ind,rng):
    with np.load(CACHE/f"{t}.npz") as z:
        node,up,k,w=[z[name] for name in ["nodes","sign","k","w"]]
    present=np.zeros(N,bool)
    present[ref["nodes"]]=True
    good=(up>=0)&present[node]
    node=node[good]
    y=up[good].astype(float)
    present[:]=False
    present[node]=True
    inc=k[present[k//N]&present[k%N]&(w>old[k])]
    now=np.zeros(N*N,np.uint8)
    now[k]=w
    pk=ref["k"]
    dec=pk[present[pk//N]&present[pk%N]&(ref["w"]>now[pk])]
    weights=degree(inc)[node]/(2*len(inc))-degree(dec)[node]/(2*len(dec))
    assert abs(weights.sum())<1e-10
    group=np.unique(ind[node],return_inverse=True)[1]
    freq=np.bincount(group)
    by=np.bincount(group,weights=y)
    total=np.bincount(group,weights=weights)
    whole=total@(by/freq)
    own=weights@y
    n=len(freq)
    m=np.zeros((n,2))
    rates=np.zeros_like(m)
    for side in [0,1]:
        mask=node%2==side
        m[:,side]=np.bincount(group[mask],weights=weights[mask],minlength=n)
        denom=np.bincount(group[~mask],minlength=n)
        sums=np.bincount(group[~mask],weights=y[~mask],minlength=n)
        rates[:,side]=np.divide(sums,denom,out=np.full(n,y.mean()),where=denom>0)
    cross=(m*rates).sum()
    order=np.argsort(freq,kind="stable")
    group_size=np.empty(n,int)
    group_size[order]=np.arange(n)*5//n
    shuffled=(group_size[None,:]+rng.random((99,n))).argsort(axis=1)[:,np.argsort(group_size,kind="stable").argsort()]
    assert (group_size[shuffled]==group_size).all()
    null=(m[None,:,:]*rates[shuffled]).sum(axis=(1,2))
    return dict(date_enc=t,cross=cross,sector=whole,stock=own,residual=own-whole,
                **{f"null{i}":a for i,a in enumerate(null)})


def run():
    rel=pq.ParquetFile("Relation.parquet",read_dictionary=["relation"])
    groups={t:sector(rel,t) for t in range(75,250)}
    target=pd.read_parquet("Train.parquet",columns=["date_enc","label"]).groupby("date_enc").label.agg(["sum","size"])
    archive=pd.read_csv("Results/V84/forecast.csv",usecols=["date_enc","start","main"])
    days,rows=[],[]
    for tag in PRIMARY+SHIFTS+["frozen"]:
        origin,a,b=TRAIN[tag]
        with np.load(CACHE/f"{origin-2}.npz") as z:
            ref=dict(z)
        old=np.zeros(N*N,np.uint8)
        old[ref["k"]]=ref["w"]
        rng=np.random.default_rng(931216+origin)
        f=pd.DataFrame([evaluate(ref,old,t,groups[t],rng) for t in range(a,b+1)]).set_index("date_enc")
        saved=archive[archive.start==(a if tag!="frozen" else 0)].set_index("date_enc").loc[f.index]
        np.testing.assert_allclose(f.stock,saved["main"],atol=1e-12,rtol=0)
        days.append(f.assign(period=tag,anchor=origin-2))
        t=target.loc[f.index]
        for k in f:
            m=metrics(f[k].to_numpy(),t["sum"].to_numpy(),t["size"].to_numpy())
            rows.append(dict(period=tag,name=k,**m))
    pd.concat(days).to_csv(OUT/"daily.csv")
    r=pd.DataFrame(rows)
    r.to_csv(OUT/"folds.csv",index=False)
    main=r[r.period.isin(PRIMARY)]
    s=main.pivot(index="name",columns="period",values="auc").join(main.groupby("name").mean(numeric_only=True))
    s["shift"]=r[r.period.isin(SHIFTS)].groupby("name").auc.mean()
    s["frozen"]=r[r.period=="frozen"].set_index("name").auc
    s.to_csv(OUT/"summary.csv")
    null=s[s.index.str.startswith("null")].auc
    print(s[~s.index.str.startswith("null")].round(6).to_string())
    print("cross wins",sum(s.loc["cross","auc"]>null),null.mean())


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
