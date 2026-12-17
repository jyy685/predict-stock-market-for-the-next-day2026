"""V43. Compute local continuation skill from a single unlabeled daily snapshot."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from snapshots_v42 import read_edges, matched_perm, LAGS

CACHE = Path("outputs/v43")
OUT = Path("Results/V43")
LAYERS = ("industry", "analyst", "holder")
REPS = 24
FIELDS = ["Stk_enc","date_enc","feature011","feature012","feature013",*LAGS]


def transitions(lag):
    """Four columns per transition. Most recent pair first."""
    assert lag.shape[1]==5 and np.isin(lag,[-1,0,1]).all()
    now, before = lag[:,:4], lag[:,1:]
    high = (before==1)&(now>=0)
    low = (before==0)&(now>=0)
    return np.stack([high,high&(now==1),low,low&(now==1)],axis=2).astype(float)


def rates(counts):
    hi,hu,lo,lu = np.moveaxis(counts,-1,0)
    h = 2*hi*lo/np.maximum(hi+lo,1e-10)
    d = hu/np.maximum(hi,1e-10)-lu/np.maximum(lo,1e-10)
    return np.where(h>0,d,0.), h


def advantage(counts, ref):
    d,h = rates(counts)
    return (d-ref)*h/(h+5), h>0


def draws(size, sector, degree, rng):
    n = len(size)
    broad = [np.arange(n)]
    narrow = [np.arange(n)]
    for _ in range(REPS):
        p = np.empty(n,int)
        p[np.argsort(size,kind="stable")] = np.lexsort((rng.random(n),size))
        broad.append(p)
        narrow.append(matched_perm(5*sector+size,degree,rng))
    return np.array(broad),np.array(narrow)


def local(graph, counts, ref, perm):
    """P maps graph slots to observed stocks. Assign each message back to P[i]."""
    n = len(counts)
    assert graph.shape==(n,n) and not graph.diagonal().any()
    assert np.array_equal(np.sort(perm,axis=1),np.broadcast_to(np.arange(n),perm.shape))
    donors = counts[perm.T].reshape(n,-1)
    summed = (graph@donors).reshape(n,len(perm),4,4)
    by_stock = np.empty_like(summed)
    by_stock[perm.T,np.arange(len(perm))] = summed
    delta, ok = advantage(by_stock,ref[:,None,:])
    features = np.stack([delta[:,:,0],delta[:,:,1:].mean(axis=2)],axis=-1)
    return features,ok.sum(axis=2)


def adjacency(edge,n,industry=False,holder=False):
    a,b,w = edge
    if holder:
        use = w>=2
        a,b,w = a[use],b[use],w[use]
    value = np.ones(len(a)) if industry else np.log1p(w.astype(float))
    mat = csr_matrix((value,(a,b)),shape=(n,n))
    assert mat.nnz==len(a) and not mat.diagonal().any()
    return mat


def snapshot(df, edges):
    assert set(df)==set(FIELDS) and df.date_enc.nunique()==1 and df.Stk_enc.is_unique
    n = len(df)
    t = int(df.date_enc.iloc[0])
    rng = np.random.default_rng(431215+t)
    lag = df[LAGS].to_numpy(dtype=int)
    counts = transitions(lag)
    market, support = rates(counts.sum(axis=0)-counts)
    assert support.min()>0
    ind,owner,analyst = edges
    graphs = [adjacency(ind,n,industry=True),adjacency(analyst,n),adjacency(owner,n,holder=True)]
    _,sector = connected_components(graphs[0],directed=False)
    assert np.array_equal(np.bincount(sector)[sector]-1,np.diff(graphs[0].indptr))
    deg = np.array([rankdata(np.diff(g.indptr))/n for g in graphs[1:]]).T
    size = (rankdata(df.feature012)-.5)/n
    broad,narrow = draws((5*size).astype(int),sector,deg.sum(axis=1),rng)
    assert np.all(sector[narrow]==sector)
    meta = dict(date_enc=t,n=n,missing=int((lag[:,0]<0).sum()),market=market.mean(),
                moved_industry=np.mean(broad[1:]!=broad[0]),moved_peers=np.mean(narrow[1:]!=narrow[0]))
    delta,usable = [],[]
    for name,g,p in zip(LAYERS,graphs,(broad,narrow,narrow)):
        diff,ok = local(g,counts,market,p)
        delta.append(diff)
        usable.append(ok)
        meta[name+"_coverage"] = np.mean(ok[:,0]>0)
        meta[name+"_complete"] = np.mean(ok[:,0]==4)
        meta[name+"_edges"] = g.nnz//2
    prev = lag[:,1:]
    prior = ((prev==1).sum(axis=1)+.5)/((prev>=0).sum(axis=1)+1)
    valid = counts[:,:,[0,2]].sum(axis=2)
    own = np.sum((lag[:,:4]==prev)*valid,axis=1)/valid.sum(axis=1).clip(1)
    sign = np.where(lag[:,0]>=0,2*lag[:,0]-1,0)
    ctrl = np.column_stack([np.ones(n),sign,rankdata(df.feature013)/n,size,
                            rankdata(df.feature011)/n,prior,own,deg])
    assert np.isfinite(ctrl).all() and np.isfinite(delta).all()
    return meta,dict(stk=df.Stk_enc.to_numpy(),control=ctrl,market=market.mean(axis=1),
                     delta=np.stack(delta,axis=2).astype(np.float32),
                     usable=np.stack(usable,axis=2).astype(np.uint8))


def chunk(args):
    split,days = args
    panel = pq.ParquetFile(split+".parquet")
    graph = pq.ParquetFile("Relation.parquet",read_dictionary=["relation"])
    rows = []
    with threadpool_limits(limits=1):
        for t in days:
            df = panel.read_row_group(t if split=="Train" else t-250,columns=FIELDS,
                                      use_threads=False).to_pandas().sort_values("Stk_enc")
            assert (df.date_enc==t).all()
            info,data = snapshot(df,read_edges(graph,t,pd.Index(df.Stk_enc)))
            np.savez(CACHE/f"day{t}.npz",**data)
            rows.append(info)
    return rows


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--validation",action="store_true")
    ap.add_argument("--workers",type=int,default=4)
    args = ap.parse_args()
    split = "Validation" if args.validation else "Train"
    if args.validation:
        assert pd.read_csv(OUT/"summary.csv").passed.any()
    days = list(range(250,275) if args.validation else range(250))
    CACHE.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for block in pool.map(chunk,[(split,days[k:k+5]) for k in range(0,len(days),5)]):
            rows.extend(block)
            if len(rows)%50==0 or len(rows)==len(days):
                print(split,len(rows),flush=True)
    table = pd.DataFrame(rows)
    assert table.date_enc.tolist()==days
    table.to_csv(OUT/f"coverage_{split}.csv",index=False,float_format="%.10g",lineterminator="\n")
    print(table.mean().to_string())
