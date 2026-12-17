"""Build label-free graph inputs, storing labels in a separate aligned array."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata

STORE = Path("outputs/v42")
OUT = Path("Results/V42")
FEATURES = [f"feature{i:03}" for i in range(1,343)]
LAGS = [f"up_lag{i}" for i in range(5)]
LAYERS = ("industry","shareholder","analyst")
N, K = 3200,12
SHAPE = {"features":((N,352),"float32"),"target":((N,),"int8"),
         "edges":((N,3,K),"int16"),"weights":((N,3,K),"float16"),
         "perm":((2,N),"int16")}


def files(mode="r"):
    if mode=="w+":
        STORE.mkdir(parents=True,exist_ok=True)
    return {name:np.memmap(STORE/(name+".bin"),mode=mode,dtype=typ,shape=(275,*dims))
            for name,(dims,typ) in SHAPE.items()}


def read_edges(data,day,ids):
    t = data.read_row_group(day,use_threads=False)
    assert (t["date_enc"].to_numpy()==day).all()
    a,b = [ids.get_indexer(t[k].to_numpy()).astype(np.int32) for k in ("Stk_enc1","Stk_enc2")]
    w = t["weight"].to_numpy()
    if min(a.min(),b.min())<0 or (a==b).any() or np.any(w<=0):
        raise ValueError("Edge outside the observed graph")
    rel = t["relation"].combine_chunks()
    values = rel.dictionary.to_pylist()
    assert set(values)==set(LAYERS)
    for name in LAYERS:
        ok = rel.indices.to_numpy()==values.index(name)
        i,j,wt = a[ok],b[ok],w[ok]
        yield np.r_[i,j],np.r_[j,i],np.r_[wt,wt]


def matched_perm(groups,degree,rng):
    order = np.lexsort((rng.random(len(groups)),degree,groups))
    _,starts,sizes = np.unique(groups[order],return_index=True,return_counts=True)
    g = np.repeat(np.arange(len(sizes)),sizes)
    block = g*len(order)+(np.arange(len(order))-starts[g])*((sizes[g]+7)//8)//sizes[g]
    p = order.copy()
    p[order] = order[np.lexsort((rng.random(len(order)),block))]
    assert np.array_equal(groups,groups[p]) and len(np.unique(p))==len(p)
    return p


def sample_graph(idx,edges,day,sz):
    n = len(idx)
    rng = np.random.default_rng(424200+day)
    nei = np.full((n,3,K),-1,np.int16)
    wt = np.zeros((n,3,K),np.float16)
    size = np.floor(5*(rankdata(sz)-.5)/n).astype(int)
    degree = np.zeros(n)
    meta = {}
    for r,(a,b,w) in enumerate(edges):
        # Randomly order the full neighbor list, then sample without replacement.
        perm = rng.permutation(n)
        mat = csr_matrix((w,(a,perm[b])),shape=(n,n))
        assert mat.nnz==len(a)
        deg = np.diff(mat.indptr)
        q = np.arange(K)[None,:]
        loc = np.where(q<deg[:,None])
        place = mat.indptr[loc[0]]+loc[1]
        neighbors = np.argsort(perm)[mat.indices[place]]
        assert np.all(loc[0]!=neighbors)
        nei[loc[0],r,loc[1]] = neighbors
        wt[loc[0],r,loc[1]] = np.log1p(mat.data[place])
        if r==0:
            _,sector = connected_components(csr_matrix((w,(a,b)),shape=(n,n)),directed=False)
            assert np.all(np.bincount(sector)[sector]==deg+1)
        else:
            degree += rankdata(deg)/n
        meta[LAYERS[r]+"_edges"] = len(a)//2
        meta[LAYERS[r]+"_coverage"] = (deg>0).mean()
        meta[LAYERS[r]+"_sampled"] = len(place)
    pp = np.stack([matched_perm(5*sector+size,degree,rng),matched_perm(size,degree,rng)])
    meta["matched_moved"],meta["broad_moved"] = (pp!=np.arange(n)).mean(axis=1)
    return nei,wt,pp,meta


def part(days):
    train = pq.ParquetFile("Train.parquet")
    val = pq.ParquetFile("Validation.parquet")
    rel = pq.ParquetFile("Relation.parquet",read_dictionary=["relation"])
    arrays = files("r+")
    records = []
    for t in days:
        table = train.read_row_group(t,use_threads=False) if t<250 else val.read_row_group(t-250,use_threads=False)
        df = table.to_pandas().sort_values("Stk_enc")
        n = len(df)
        assert n<=N and df.Stk_enc.is_unique and (df.date_enc==t).all()
        assert df.label.isin([0,1]).all()
        x = df[FEATURES].to_numpy(np.float32)
        up = df[LAGS].to_numpy()
        assert np.isfinite(x).all() and np.isin(up,[-1,0,1]).all()
        x = np.column_stack([x.clip(-6,6),np.where(up<0,0,2*up-1),up<0])
        ids = pd.Index(df.Stk_enc)
        ei,w,perm,meta = sample_graph(ids,read_edges(rel,t,ids),t,df.feature012.to_numpy())
        arrays["features"][t,:n] = x
        arrays["target"][t] = -1
        arrays["target"][t,:n] = df.label.to_numpy()
        arrays["edges"][t] = -1
        arrays["edges"][t,:n] = ei
        arrays["weights"][t,:n] = w
        arrays["perm"][t] = np.arange(N)
        arrays["perm"][t,:,:n] = perm
        records.append(dict(date_enc=t,n=n,**meta))
    return records


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    files("w+")
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for rec in pool.map(part,[range(i,i+5) for i in range(0,275,5)]):
            rows+=rec
            if len(rows)%50==0:
                print(len(rows),flush=True)
    frame = pd.DataFrame(rows)
    assert frame.loc[:249,"n"].sum()==794935 and frame.loc[250:,"n"].sum()==79904
    frame.to_csv(OUT/"coverage.csv",index=False,float_format="%.9g",lineterminator="\n")
    print(frame.iloc[:250].mean().to_string())
