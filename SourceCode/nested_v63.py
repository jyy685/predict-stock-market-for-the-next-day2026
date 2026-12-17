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
    from statement_v63 import CACHE,quadratic
    ig=(ind+ind.T).astype('float32')
    ig.resize(g.shape)
    assert ig.nnz==2*len(i) and ig.diagonal().sum()==0
    basis,_=extend(own,idx,edges,ig)
    graphs={'industry':None,'industry_real':g}
    for j in range(9):
        perm=np.arange(len(names)+1)
        for t in np.unique(group):
            ix=np.flatnonzero(group==t)
            perm[ix]=rng.permutation(ix)
        assert np.all(group[perm[:-1]]==group)
        graphs['industry_fake'+str(j+1)]=g[perm,:][:,perm]
    rng=np.random.default_rng(SEED+1)
    boot=[]
    for _ in FOLDS:
        counts=np.zeros((2000,50))
        inds=(rng.integers(50,size=(2000,10,1))+np.arange(5))%50
        np.add.at(counts,(np.arange(2000)[:,None],inds.reshape(-1,50)),1)
        boot.append(counts)
    dist={}
    for name,graph in graphs.items():
        if graph is None:
            x=basis
        else:
            ext,_=extend(own,idx,edges,graph)
            x=np.column_stack([basis,ext[:,21:]])
            del ext
        p=[]
        ds=[]
        for k,start in enumerate(FOLDS):
            a,b=edges[[start,start+50]]
            s=predict(x,y,edges,start)
            p.append(s)
            r,w,den,_,daily=block_metrics(y[a:b],d[a:b],s)
            rows.append(dict(name=name,start=start,pooled=r['pooled'],daily=r['daily'],sparse12=r['sparse12']))
            u=boot[k]
            ds.append(np.column_stack([quadratic(u,w)/quadratic(u,den),u@daily/50]))
        dist[name]=np.mean(ds,axis=0)
        if 'fake' not in name:np.save(CACHE/(name+'.npy'),np.concatenate(p))
        print(name,pd.DataFrame(rows[-3:]).mean(numeric_only=True).to_dict(),flush=True)
        del x
    z=pd.DataFrame(rows)
    z.to_csv(OUT/'nested.csv',index=False)
    print(z.groupby('name').mean())
    contrasts=[]
    for key,ref in [('industry',dist['industry']),('industry_fake',np.mean(list(dist.values())[2:],axis=0))]:
        diff=dist['industry_real']-ref
        lo,hi=np.quantile(diff,[.025,.975],axis=0)
        contrasts.append(dict(reference=key,low=lo[0],high=hi[0],daily_low=lo[1],daily_high=hi[1]))
    pd.DataFrame(contrasts).to_csv(OUT/'nested_ci.csv',index=False)
    print(contrasts)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
