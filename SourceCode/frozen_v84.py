"""Frozen analyst graph replacement: inputs first, labels only at scoring."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from retrieval_v65 import metrics
from edges_v84 import CACHE,OUT,N


def degree(k):
    return (np.bincount(k//N,minlength=N)+np.bincount(k%N,minlength=N)).astype(float)


def infer(t,anchor,old,seed,sector=None):
    with np.load(CACHE/f"{t}.npz") as curr:
        node=curr["nodes"]
        flags=curr["sign"]
        z=curr["size"]
        k=curr["k"]
        w=curr["w"]
    valid=np.zeros(N,bool)
    valid[anchor["nodes"]]=True
    keep=valid[node]&(flags>=0)
    nodes=node[keep]
    y=flags[keep].astype(float)
    valid[:]=False
    valid[nodes]=True
    present=valid[k//N]&valid[k%N]
    inc=k[present&(w>old[k])]
    pk=anchor["k"]
    now=np.zeros(N*N,np.uint8)
    now[k]=w
    dec=pk[valid[pk//N]&valid[pk%N]&(anchor["w"]>now[pk])]
    assert min(len(inc),len(dec))>0
    dg=degree(k[present])[nodes]
    a=degree(inc)[nodes]/(2*len(inc))
    b=degree(dec)[nodes]/(2*len(dec))
    np.testing.assert_allclose([a.sum(),b.sum()],[1,1])
    def bucket(x):
        return ((rankdata(x)-.5)*5/len(x)).astype(int)
    cell=bucket(z[keep])*5+bucket(dg)
    if sector is not None:
        cell=cell+25*sector[nodes]
    exp=np.bincount(cell,weights=y)[cell]/np.bincount(cell)[cell]
    rng=np.random.default_rng(seed+t)
    ix=(cell+rng.random((99,len(nodes)))).argsort(axis=1)[:,np.argsort(cell,kind="stable").argsort()]
    assert (cell[ix]==cell).all()
    null=y[ix]@(a-b)
    row=dict(date_enc=t,n=len(nodes),rise=len(inc),fall=len(dec),main=y@(a-b),
             growth=(len(inc)-len(dec))/(len(inc)+len(dec)),
             new=y@a-y.mean(),old=y@b-y.mean(),static=y@dg/dg.sum()-y.mean(),
             level=w[present].mean(),flat=0.)
    row.update(expected=exp@(a-b),residual=(y-exp)@(a-b))
    return dict(**row,**{f"perm{i}":p for i,p in enumerate(null)})


def run():
    blocks=[]
    for tag in [100,150,200,75,125,175,0]:
        end=tag-2 if tag else 98
        days=np.arange(tag,tag+50) if tag else np.arange(150,250)
        assert end<=days.min()-2
        with np.load(CACHE/f"{end}.npz") as z:
            anchor=dict(z)
        old=np.zeros(N*N,np.uint8)
        old[anchor["k"]]=anchor["w"]
        blocks.append(pd.DataFrame([infer(t,anchor,old,841216+end) for t in days]).assign(start=tag,anchor=end))
    df=pd.concat(blocks,ignore_index=True)
    df.to_csv(OUT/"forecast.csv",index=False)
    raw=pd.read_parquet("Train.parquet",columns=["date_enc","label"])
    labels=raw.groupby("date_enc").label.agg(["sum","size"])
    rows=[]
    for tag,g in df.groupby("start"):
        lab=labels.loc[g.date_enc]
        for k in ["main","growth","new","old","static","level","flat",*[f"perm{i}" for i in range(99)]]:
            rows.append(dict(start=tag,name=k,**metrics(g[k].to_numpy(),lab["sum"].to_numpy(),lab["size"].to_numpy())))
    r=pd.DataFrame(rows)
    r.to_csv(OUT/"folds.csv",index=False)
    m=r[r.start.isin([100,150,200])]
    s=m.pivot(index="name",columns="start",values="auc").join(m.groupby("name")[["auc","far","fixed12"]].mean())
    s["shift"]=r[r.start.isin([75,125,175])].groupby("name").auc.mean()
    s["frozen"]=r[r.start==0].set_index("name").auc
    s.to_csv(OUT/"summary.csv")
    fake=s.index.str.startswith("perm")
    print(s[~fake].to_string())
    print("null",s[fake].auc.quantile([.05,.5,.95]),s[fake].auc.mean(),(s.loc["main","auc"]>s[fake].auc).sum())


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
