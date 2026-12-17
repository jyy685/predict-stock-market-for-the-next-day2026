"""Stricter placebo conditional on day-zero industry and size. Post-hoc."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from statement_v63 import OUT,anchor,inputs,extend,predict,FOLDS,block_metrics,csr_matrix,SEED

def run():
    names,maps=anchor(save=False)
    g=maps[0]
    cols=["date_enc","Stk_enc1","Stk_enc2","relation"]
    a=pq.ParquetFile("Relation.parquet").read_row_group(0,columns=cols,use_threads=False).to_pandas()
    assert a.date_enc.eq(0).all()
    a=a[a.relation=="industry"]
    i,j=names.get_indexer(a.Stk_enc1),names.get_indexer(a.Stk_enc2)
    assert i.min()>=0 and j.min()>=0
    ind=csr_matrix((np.ones(len(i)),(i,j)),shape=(len(names),len(names)))
    n,sector=connected_components(ind,directed=False)
    assert np.sum(np.bincount(sector)*(np.bincount(sector)-1))==2*len(i)
    f,idx,edges,own=inputs(names)
    np.testing.assert_array_equal(names,f.Stk_enc[:len(names)])
    size=((rankdata(own[:len(names),4])-.5)/len(names)*3).astype(int)
    group=sector*3+size
    y=f.label.to_numpy(float)
    d=f.date_enc.to_numpy()
    rng=np.random.default_rng(SEED+2)
    rows=[]
    source,target=g.nonzero()
    inside=(sector[source]==sector[target]).mean()
    for j in range(9):
        perm=np.arange(len(names)+1)
        for t in np.unique(group):
            ix=np.flatnonzero(group==t)
            perm[ix]=rng.permutation(ix)
        assert np.all(group[perm[:-1]]==group)
        fake=g[perm,:][:,perm]
        shared=g.multiply(fake).sum()/g.nnz
        x,_=extend(own,idx,edges,fake)
        for start in FOLDS:
            a,b=edges[[start,start+50]]
            s=predict(x,y,edges,start)
            r=block_metrics(y[a:b],d[a:b],s)[0]
            rows.append(dict(fake=j+1,start=start,pooled=r['pooled'],daily=r['daily'],inside=inside,retained=shared))
    z=pd.DataFrame(rows)
    z.to_csv(OUT/'industry.csv',index=False)
    print(z.groupby('fake').mean())
    print(z.mean())
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
