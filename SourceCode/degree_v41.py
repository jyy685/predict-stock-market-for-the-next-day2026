"""Matched degree permutations for the post-hoc sync diagnostic. Train only."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from graph_v41 import FIELDS, LAYERS, OUT, CACHE, directed, center, assign


def stratify(cell,strength,valid):
    # Partition the ascending degree order into nearly equal groups of at most eight.
    # Never cross a zero/positive boundary. Do not move missing nodes.
    label = 2*cell + (strength>0)
    indices = np.flatnonzero(valid)
    order = indices[np.lexsort((strength[indices],label[indices]))]
    _,starts,sizes = np.unique(label[order],return_index=True,return_counts=True)
    k = np.repeat(np.arange(len(starts)),sizes)
    sizes = sizes[k]
    local = (np.arange(len(order))-starts[k])*((sizes+7)//8)//sizes
    codes = np.zeros(len(cell),dtype=int)
    codes[order] = np.unique(k*len(cell)+local,return_inverse=True)[1]
    return codes


def expectation(matrix,blocks,valid,residual):
    """Exact E[x' W x] under uniform permutation without replacement in each block."""
    i,j = matrix.nonzero()
    assert np.all(i!=j) and matrix.has_sorted_indices
    z = blocks[valid]
    size = np.bincount(z).clip(1)
    mean = np.bincount(z,residual[valid])/size
    var = np.bincount(z,(residual[valid]-mean[z])**2)/size
    mu = np.zeros(len(valid))
    mu[valid] = mean[z]
    same = valid[i]&valid[j]&(blocks[i]==blocks[j])
    if not (size[blocks[i[same]]]>=2).all():
        raise AssertionError("Invalid within-block edge")
    term = var/(size-1).clip(1)
    return mu@(matrix@mu)-matrix.data[same]@term[blocks[i[same]]]


def worker(chunk):
    with threadpool_limits(limits=1):
        data = pq.ParquetFile("Train.parquet")
        rel = pq.ParquetFile("Relation.parquet",read_dictionary=["relation"])
        rows = []
        for t in chunk:
            day = data.read_row_group(t,columns=FIELDS,use_threads=False).to_pandas().sort_values("Stk_enc")
            table = rel.read_row_group(t,use_threads=False)
            assert (table["date_enc"].to_numpy()==t).all() and day.date_enc.eq(t).all()
            n = len(day)
            i,j = [pd.Index(day.Stk_enc).get_indexer(table[k].to_numpy()) for k in ("Stk_enc1","Stk_enc2")]
            valid = day.up_lag0.to_numpy()>=0
            codes = table["relation"].combine_chunks()
            w = table["weight"].to_numpy().astype(float)
            masks = {key:codes.indices.to_numpy()==q for q,key in enumerate(codes.dictionary.to_pylist())}
            keep = masks["industry"]
            ind = csr_matrix((w[keep],(i[keep],j[keep])),shape=(n,n))
            _,sector = connected_components(ind,directed=False)
            cell = 5*sector+np.floor((rankdata(day.feature012)-.5)*5/n).astype(int)
            with np.load(CACHE/f"day{t}.npz") as f:
                real = f["market"][[1,4],0]
            for ix,(kind,take) in enumerate(zip(LAYERS,[masks["analyst"],masks["shareholder"]&(w>=2)])):
                matrix = csr_matrix((np.tile(np.log1p(w[take]),2),directed(i[take],j[take])),shape=(n,n))
                strength = np.ravel(matrix.sum(axis=1))
                blocks = stratify(cell,strength,valid)
                kept = np.bincount(blocks[valid])[blocks[valid]]
                z = assign(day.up_lag0.to_numpy(),blocks,5000+t+ix*1000)
                e = np.zeros_like(z)
                e[valid] = center(z[valid],cell[valid])
                den = np.sum(e**2,axis=0)*(valid.astype(float)@(matrix@valid.astype(float)))/valid.sum()
                moran = np.sum(e*(matrix@e),axis=0)/den
                expected = expectation(matrix,blocks,valid,e[:,0])/den[0]
                np.testing.assert_allclose(den,den[0],rtol=1e-12,atol=1e-12)
                np.testing.assert_allclose(moran[0],real[ix],rtol=0,atol=1e-11)
                rows.append(dict(date_enc=t,layer=kind,movable=np.mean(kept>1),
                                 change=np.mean(z[valid,1:]!=z[valid,:1]),real=moran[0],
                                 null=moran[1:].mean(),expected=expected,above_max=int(moran[0]>max(moran[1:])),
                                 **{f"rep{r}":v for r,v in enumerate(moran[1:],1)}))
        return rows


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        all_rows = []
        for chunk in pool.map(worker,[range(i,i+10) for i in range(0,250,10)]):
            all_rows.extend(chunk)
    frame = pd.DataFrame(all_rows)
    frame.to_csv(OUT/"degree.csv",index=False,float_format="%.14g",lineterminator="\n")
    print(frame.groupby("layer")[["real","null","movable","change","above_max"]].mean())
