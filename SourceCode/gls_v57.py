"""V57 train-only GLS breadth with matched weight randomization. Run from repo root."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix, eye
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, cg
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

OUT = Path('Results/V57')
LAGS = [f'up_lag{i}' for i in range(5)]
FIELDS = ['date_enc','Stk_enc','feature012',*LAGS]
SEED = 2026121657
REPS = 24
K = 0.03


def build(day, rel):
    assert set(day) == set(FIELDS) and day.Stk_enc.is_unique
    assert day.date_enc.nunique()==1 and np.all(rel['date_enc'].to_numpy()==day.date_enc.iloc[0])
    n = len(day)
    index = pd.Index(day.Stk_enc)
    i,j = [index.get_indexer(rel[key].to_numpy()) for key in ['Stk_enc1','Stk_enc2']]
    assert i.min()>=0 and j.min()>=0 and np.all(i!=j)
    cat = rel['relation'].combine_chunks()
    mask = {k:cat.indices.to_numpy()==idx for idx,k in enumerate(cat.dictionary.to_pylist())}
    raw = rel['weight'].to_numpy()
    ind = mask['industry']
    g = csr_matrix((np.ones(ind.sum()),(i[ind],j[ind])),shape=(n,n))
    m,sector = connected_components(g,directed=False)
    pop = np.bincount(sector)
    assert pop@(pop-1)==2*ind.sum() and np.all(g.data==1)
    group = csr_matrix((np.ones(n),(np.arange(n),sector)),shape=(n,m))
    mats,degs = [group],[]
    for pick in [mask['analyst'],mask['shareholder'] & (raw>=2)]:
        a = csr_matrix((np.log1p(raw[pick].astype(float)),(i[pick],j[pick])),shape=(n,n))
        a = (a+a.T).tocsr()
        degs.append(rankdata(np.asarray(a.sum(axis=1)).ravel())/n)
        a = a+eye(n,format='csr')
        mats.append(a.multiply(np.asarray(a.multiply(a).sum(axis=1))**(-.5)).tocsr())
    # Match on industry, size quintile and nearby combined degree rank in blocks of <=8.
    size = ((rankdata(day.feature012)-.5)*5/n).astype(int)
    group_id = 5*sector+size
    order = np.lexsort((degs[0]+degs[1],group_id))
    off = np.cumsum(np.r_[0,np.bincount(group_id)[:-1]])
    cell = np.empty(n,dtype=int)
    cell[order] = n*group_id[order]+(np.arange(n)-off[group_id[order]])//8
    cell = np.unique(cell,return_inverse=True)[1]
    return sector,cell,mats


def weights(idx,sector,cell,mats,rng):
    b = [a[idx] for a in mats]
    def matvec(x):
        return x+K*sum(a@(a.T@x) for a in b)
    n = len(idx)
    w,status = cg(LinearOperator((n,n),matvec,dtype=float),np.ones(n),rtol=1e-9)
    assert status==0 and np.isfinite(w).all()
    w /= w.sum()
    s = sector[idx]
    ind = 1/(1+K*np.bincount(s)[s])
    group = cell[idx]
    matched = np.bincount(group,weights=w)[group]/np.bincount(group)[group]
    dest = np.argsort(group,kind='stable')
    shuffled = np.empty((REPS,n))
    for row in shuffled:
        row[dest] = w[np.lexsort((rng.random(n),group))]
    all_w = np.vstack([np.full(n,1/n),ind/ind.sum(),matched,w,shuffled])
    np.testing.assert_allclose(all_w.sum(axis=1),1.,atol=1e-10)
    return all_w


def snapshot(day,rel):
    t = int(day.date_enc.iloc[0])
    rng = np.random.default_rng(SEED+t)
    sector,cell,mats = build(day,rel)
    lag = day[LAGS].to_numpy(float)
    assert np.isin(lag,[-1,0,1]).all()
    x = lag[:,0]
    valid = x>=0
    folds = rng.permutation(sector.max()+1)[sector]%5
    errors = []
    for f in range(5):
        src = np.flatnonzero(valid & (folds!=f))
        dst = np.flatnonzero(valid & (folds==f))
        assert not np.intersect1d(sector[src],sector[dst]).size and dst.size>0
        w = weights(src,sector,cell,mats,rng)
        errors.append(w@x[src]-x[dst].mean())
    mse = np.mean(np.square(errors),axis=0)
    src = np.flatnonzero(valid)
    w = weights(src,sector,cell,mats,rng)
    breadth,industry,matched,*gls = w@x[src]
    gap = np.asarray(gls)-matched
    return dict(date_enc=t,breadth=breadth,week=np.mean([a[a>=0].mean() for a in lag.T]),
                ind_gap=industry-breadth,group_gap=matched-industry,
                negative=(w[3]<0).mean(),ess=1/(w[3]@w[3]),n=len(src),
                mse_equal=mse[0],mse_ind=mse[1],mse_group=mse[2],mse_full=mse[3],
                mse_perm=mse[4:].mean(),**{f'gap_{k}':v for k,v in enumerate(gap)})


def features():
    train = pq.ParquetFile('Train.parquet')
    rel = pq.ParquetFile('Relation.parquet',read_dictionary=['relation'])
    rows = []
    for t in range(250):
        day = train.read_row_group(t,columns=FIELDS,use_threads=False).to_pandas().sort_values('Stk_enc')
        assert day.date_enc.iloc[0]==t
        rows.append(snapshot(day,rel.read_row_group(t,use_threads=False)))
        if t%50==49:
            print('Train features',t+1,flush=True)
    out = pd.DataFrame(rows)
    assert np.isfinite(out.to_numpy()).all()
    out.to_csv(OUT/'daily.csv',index=False)
    return out


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        features()
