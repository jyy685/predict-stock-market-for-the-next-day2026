"""Training-only analyst event lag audit and frozen graph contrasts."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
from dynamics_v84 import N,OUT
CACHE=Path("outputs/v84")
CACHE.mkdir(exist_ok=True,parents=True)


def extract():
    rel=pq.ParquetFile("Relation.parquet",read_dictionary=["relation"])
    raw=pd.read_parquet("Train.parquet",columns=["date_enc","Stk_enc","up_lag0","feature012"])
    count=pd.read_csv(OUT/"dynamics.csv").query("layer=='analyst'").set_index("date_enc")
    old=np.zeros(N*N,dtype=np.uint8)
    prev=np.zeros(N,bool)
    pk=np.empty(0,dtype=int)
    ups,downs=[],[]
    for t,g in raw.groupby("date_enc"):
        assert 0<=t<=249
        nodes=g.Stk_enc.to_numpy()
        present=np.zeros(N,bool)
        present[nodes]=True
        r=rel.read_row_group(t,use_threads=False)
        assert np.all(r['date_enc'].to_numpy()==t)
        cat=r['relation'].combine_chunks()
        mask=cat.indices.to_numpy()==cat.dictionary.to_pylist().index("analyst")
        u,v,w=[r[j].to_numpy()[mask] for j in ["Stk_enc1","Stk_enc2","weight"]]
        k=u*N+v
        oldw=old[k]
        up=k[prev[u]&prev[v]&(w>oldw)]
        old[pk]=0
        old[k]=w
        # Compute decreases from the preceding graph directly.
        if t:
            down=pk[present[pk//N]&present[pk%N]&(pw>old[pk])]
            assert len(up)==count.at[t,"added"]+count.at[t,"rise"]
            assert len(down)==count.at[t,"lost"]+count.at[t,"fall"]
        else:
            down=np.empty(0,dtype=int)
        ups.append(up)
        downs.append(down)
        np.savez(CACHE/f"{t}.npz",k=k,w=w.astype(np.uint8),nodes=nodes,
                 sign=g.up_lag0.to_numpy(),size=g.feature012.to_numpy())
        prev,pk,pw=present,k,w
        if t%50==49: print("Extract",t+1,flush=True)
    def stacked(ls):
        lens=np.array([len(a) for a in ls])
        return np.concatenate(ls),np.r_[0,lens.cumsum()]
    a,ap=stacked(ups)
    b,bp=stacked(downs)
    _,j=np.unique(np.r_[a,b],return_inverse=True)
    def indicator(j,ptr):
        return csr_matrix((np.ones(len(j)),j,ptr),shape=(250,len(a)+len(b)))
    crossed=(indicator(j[:len(a)],ap)@indicator(j[len(a):],bp).T).toarray()
    rows=[]
    for lag in range(1,181):
        start=np.arange(1,250-lag)
        den=np.diff(ap)[start]
        counts=crossed[start,start+lag]
        for tag,m in [("all",start>0),("early",start<=124),("late",start>124)]:
            if not m.any(): continue
            rows.append(dict(group=tag,lag=lag,n=m.sum(),n_up=den[m].sum(),both=counts[m].sum(),
                ratio=counts[m].sum()/den[m].sum(),day_avg=np.mean(counts[m]/den[m])))
    result=pd.DataFrame(rows)
    result.to_csv(OUT/"lags.csv",index=False)
    print(result.groupby("group").apply(lambda x:x.nlargest(5,"ratio"),include_groups=False))
    np.save(CACHE/"crossed.npy",crossed)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        extract()
