"""Additional within-industry test and day-block uncertainty."""
from frozen_v84 import OUT,CACHE,N,infer,metrics
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import pyarrow.parquet as pq


def bootstrap(s,p,n,rng):
    mat=np.subtract.outer(s,s)
    den=np.outer(p,n-p)
    w=(.5*np.sign(mat))*den
    start=rng.integers(50,size=(2999,10))
    ids=((start[:,:,None]+np.arange(5))%50).reshape(-1,50)
    weights=np.zeros((len(ids),50))
    np.add.at(weights,(np.arange(len(ids))[:,None],ids),1)
    return ((weights@w)*weights).sum(1)/((weights@den)*weights).sum(1)


def run():
    rel=pq.ParquetFile("Relation.parquet",read_dictionary=["relation"])
    labels=pd.read_parquet("Train.parquet",columns=["date_enc","label"]).groupby("date_enc").label.agg(["sum","size"])
    saved=pd.read_csv(OUT/"forecast.csv")
    rng=np.random.default_rng(840001)
    samples=[]
    rows=[]
    for start in [100,150,200]:
        end=start-2
        with np.load(CACHE/f"{end}.npz") as z:
            anchor=dict(z)
        old=np.zeros(N*N,np.uint8)
        old[anchor["k"]]=anchor["w"]
        forecasts=[]
        for t in range(start,start+50):
            r=rel.read_row_group(t,use_threads=False)
            assert (r["date_enc"].to_numpy()==t).all()
            cat=r["relation"].combine_chunks()
            take=cat.indices.to_numpy()==cat.dictionary.to_pylist().index("industry")
            u,v=[r[k].to_numpy()[take] for k in ["Stk_enc1","Stk_enc2"]]
            m,sector=connected_components(csr_matrix((np.ones(len(u)),(u,v)),shape=(N,N)),directed=False)
            pop=np.bincount(sector)
            assert pop@(pop-1)==2*len(u)
            forecasts.append(infer(t,anchor,old,841216+end,sector))
        f=pd.DataFrame(forecasts)
        np.testing.assert_allclose(f["main"],saved[saved.start==start]["main"],atol=1e-12)
        q=labels.loc[f.date_enc]
        p,n=q["sum"].to_numpy(),q["size"].to_numpy()
        samples.append(bootstrap(f["main"].to_numpy(),p,n,rng))
        for k in ["main","expected","residual",*[f"perm{i}" for i in range(99)]]:
            s=f[k].to_numpy()
            a=metrics(s,p,n)
            a["first"]=metrics(s[:25],p[:25],n[:25])["auc"]
            a["last"]=metrics(s[25:],p[25:],n[25:])["auc"]
            rows.append(dict(start=start,name=k,**a))
    r=pd.DataFrame(rows)
    r.to_csv(OUT/"industry_check.csv",index=False)
    g=r.groupby("name").mean(numeric_only=True)
    null=g[g.index.str.startswith("perm")].auc
    lo,hi=np.quantile(np.mean(samples,axis=0),[.025,.975])
    checks=dict(low=lo,high=hi,beats=int((g.loc["main","auc"]>null).sum()),null_avg=null.mean())
    pd.DataFrame([checks]).to_csv(OUT/"extra.csv",index=False)
    print(g.loc[["main","expected","residual"]],checks)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
