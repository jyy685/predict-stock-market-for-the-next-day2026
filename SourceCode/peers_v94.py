"""Industry peer breadth, leaving the analyst endpoint out. No test inference."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from flags_v92 import sector,bins
from frozen_v84 import degree,N,CACHE
from retrieval_v65 import metrics
from review_v24 import TRAIN,PRIMARY,SHIFTS
from stress_v14 import sample_dates
from levels_v78 import batch
from industry_v84 import bootstrap
OUT=Path("Results/V94")


def snapshot(z,ref,prior,now,group,halves):
    node,up,size,k,w=[z[key] for key in ["nodes","sign","size","k","w"]]
    keep=np.zeros(N,bool)
    keep[ref["nodes"]]=True
    ok=keep[node]&(up>=0)
    node,y=node[ok],up[ok].astype(float)
    keep[:]=False
    keep[node]=True
    edge=keep[k//N]&keep[k%N]
    inc=k[edge&(w>prior[k])]
    pk=ref["k"]
    dec=pk[keep[pk//N]&keep[pk%N]&(ref["w"]>now[pk])]
    assert min(len(inc),len(dec))>0
    add=degree(inc)[node]/(2*len(inc))
    sub=degree(dec)[node]/(2*len(dec))
    dg=degree(k[edge])[node]
    g=np.unique(group[node],return_inverse=True)[1]
    ng=g.max()+1
    n=np.bincount(g)
    sums=np.bincount(g,y)
    peer=np.divide(sums[g]-y,n[g]-1,out=np.full_like(y,y.mean()),where=n[g]>1)
    delta=add-sub
    cell=bins(size[ok],5)*5+bins(dg,5)
    expected=np.bincount(cell,delta)[cell]/np.bincount(cell)[cell]
    net=np.bincount(g,delta)
    exclude=np.argmax(abs(net))
    use=g!=exclude
    drop=peer[use]@(add[use]/add[use].sum()-sub[use]/sub[use].sum())
    result=dict(leave=peer@delta,drop=drop,residual=peer@(delta-expected),
                static=peer@(dg/dg.sum()-1/len(y)),stock=y@delta,sector=net@(sums/n))
    if halves is not None:
        h=halves[:,node]
        codes=2*g[None,:]+h+2*ng*np.arange(len(h))[:,None]
        code=codes.ravel()
        def agg(w):
            return np.bincount(code,np.tile(w,len(h)),minlength=2*ng*len(h)).reshape(len(h),ng,2)
        den=agg(np.ones(len(y)))
        rate=np.divide(agg(y),den,out=np.full_like(den,y.mean()),where=den>0)
        vals=(rate[:,:,::-1]*agg(delta)).sum(axis=(1,2))
        result.update({f"split{i}":v for i,v in enumerate(vals)})
    return result


def val_cache(rel,raw,t):
    assert 250<=t<=274
    f=rel.read_row_group(t,use_threads=False)
    assert np.all(f["date_enc"].to_numpy()==t)
    cats=f["relation"].combine_chunks()
    idx=cats.indices.to_numpy()==cats.dictionary.to_pylist().index("analyst")
    u,v,w=[f[k].to_numpy()[idx] for k in ["Stk_enc1","Stk_enc2","weight"]]
    h=raw[raw.date_enc==t]
    return dict(nodes=h.Stk_enc.to_numpy(),sign=h.up_lag0.to_numpy(),size=h.feature012.to_numpy(),k=u*N+v,w=w)


def run():
    rel=pq.ParquetFile("Relation.parquet",read_dictionary=["relation"])
    rng=np.random.default_rng(941216)
    halves=np.vstack([np.arange(N)%2,rng.integers(2,size=(99,N))])
    target=pd.read_parquet("Train.parquet",columns=["date_enc","label"]).groupby("date_enc").label.agg(["sum","size"])
    archive=pd.read_csv("Results/V93/daily.csv",usecols=["period","date_enc","cross","stock","sector"])
    sectors={}
    rows,days,bt=[],[],[]
    def evaluate(tag,origin,a,b,val=None):
        assert origin-2<a and b<=274
        with np.load(CACHE/f"{origin-2}.npz") as z:
            ref=dict(z)
        prior=np.zeros(N*N,np.uint8)
        prior[ref["k"]]=ref["w"]
        now=np.zeros_like(prior)
        items=[]
        for t in range(a,b+1):
            if t not in sectors:
                if t<250:
                    sectors[t]=sector(rel,t)
                else:
                    sectors[t]=validation_sector(rel,t)
            if val is None:
                with np.load(CACHE/f"{t}.npz") as z:
                    current=dict(z)
            else:
                current=val_cache(rel,val,t)
            k=current["k"]
            now[k]=current["w"]
            result=snapshot(current,ref,prior,now,sectors[t],halves if tag in PRIMARY else None)
            now[k]=0
            items.append(dict(date_enc=t,**result))
        frame=pd.DataFrame(items).set_index("date_enc")
        assert np.isfinite(frame.to_numpy()).all()
        if tag in PRIMARY:
            check=archive[archive.period==tag].set_index("date_enc")
            for col,src in [("split0","cross"),("stock","stock"),("sector","sector")]:
                np.testing.assert_allclose(frame[col],check[src],atol=1e-12,rtol=0)
        p,n=[target.loc[frame.index,c].to_numpy() for c in ["sum","size"]]
        days.append(frame.assign(period=tag,anchor=origin-2))
        for name in frame:
            score=frame[name].to_numpy()
            vals=metrics(score,p,n)
            rows.append(dict(period=tag,name=name,**vals))
            if name=="leave" and tag in PRIMARY:
                bt.append(bootstrap(score,p,n,rng))
        if tag=="early":
            ids=sample_dates(rng,200,16,5000,5)[0]
            samples={k:batch(frame[k].to_numpy()[ids],p[ids],n[ids]) for k in frame}
            stats=pd.DataFrame(samples).describe(percentiles=[.05,.5,.95]).T
            stats.to_csv(OUT/"sparse.csv")
    for tag in PRIMARY+SHIFTS+["frozen"]:
        evaluate(tag,*TRAIN[tag])
    evaluate("early",50,50,249)
    r=pd.DataFrame(rows)
    main=r[r.period.isin(PRIMARY)]
    s=main.pivot(index="name",columns="period",values="auc").join(main.groupby("name").mean(numeric_only=True))
    s["shift"]=r[r.period.isin(SHIFTS)].groupby("name").auc.mean()
    s["frozen"]=r[r.period=="frozen"].set_index("name").auc
    splits=s.loc[[f"split{i}" for i in range(1,100)],"auc"]
    lo,hi=np.quantile(.5+np.mean(bt,axis=0),[.025,.975])
    pd.DataFrame([dict(low=lo,high=hi,split_min=splits.min(),split_max=splits.max(),
                       split_mean=splits.mean(),positive=(splits>.5).sum())]).to_csv(OUT/"checks.csv",index=False)
    print(s[~s.index.str.startswith("split")].round(6).to_string(),lo,hi,(splits>.5).sum(),flush=True)
    s.to_csv(OUT/"summary.csv")
    if (min(s.loc["leave",PRIMARY+["shift","frozen"]])>.5 and s.loc["leave","auc"]>s.loc["static","auc"]
            and (splits>.5).sum()>=90 and s.loc["drop","auc"]>.5):
        val=pd.read_parquet("Validation.parquet",columns=["date_enc","Stk_enc","label","feature012","up_lag0"])
        target=pd.concat([target,val.groupby("date_enc").label.agg(["sum","size"])])
        evaluate("validation",250,250,274,val.drop(columns="label"))
        print(pd.DataFrame(rows).tail(6).round(6).to_string(index=False))
    pd.DataFrame(rows).to_csv(OUT/"folds.csv",index=False)
    pd.concat(days).to_csv(OUT/"daily.csv")


def validation_sector(rel,t):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    assert 250<=t<=274
    f=rel.read_row_group(t,use_threads=False)
    assert (f["date_enc"].to_numpy()==t).all()
    cats=f["relation"].combine_chunks()
    ok=cats.indices.to_numpy()==cats.dictionary.to_pylist().index("industry")
    a,b=[f[k].to_numpy()[ok] for k in ["Stk_enc1","Stk_enc2"]]
    _,g=connected_components(csr_matrix((np.ones(len(a)),(a,b)),shape=(N,N)),directed=False)
    n=np.bincount(g)
    assert n@(n-1)==2*len(a)
    return g


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
