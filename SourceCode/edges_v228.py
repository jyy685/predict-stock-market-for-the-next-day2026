"""Direct edge products vs degree-only mixing, on historical row groups 0..274."""
from event_v96 import panel as snapshots,valid
from screen_v226 import inputs,threadpool_limits,np,pd,Path
import pyarrow.parquet as pq
from numba import njit
D=Path("Results/V228")
@njit
def products(u,v,x):
    a=np.zeros(5)
    for i,j in zip(u,v):
        for k in range(5):a[k]+=x[i,k]*x[j,k]
    return a/len(u)
def rebuild():
    rel=pq.ParquetFile("Relation.parquet",read_dictionary=['relation'])
    ref=inputs(True)[1]
    rows=[]
    for split in ['Train','Validation']:
        data=snapshots(split)
        cols=['up_lag'+str(k) for k in range(5)]
        h=data[valid(data)&(data[cols]>=0).all(axis=1)]
        for d,g in h.groupby('date_enc'):
            assert 0<=d<=274 and (d<250)==(split=='Train')
            edges=rel.read_row_group(int(d),columns=['date_enc','relation','Stk_enc1','Stk_enc2'],use_threads=False)
            assert (edges['date_enc'].to_numpy()==d).all()
            cat=edges['relation'].combine_chunks()
            sel=cat.indices.to_numpy()==cat.dictionary.to_pylist().index('analyst')
            idx=pd.Index(g.Stk_enc.values);assert idx.is_unique
            u=idx.get_indexer(edges['Stk_enc1'].to_numpy()[sel])
            v=idx.get_indexer(edges['Stk_enc2'].to_numpy()[sel])
            keep=(u>=0)&(v>=0);u=u[keep];v=v[keep]
            deg=np.bincount(np.r_[u,v],minlength=len(g))
            l,r,w=g[['v_bounce','v_pullback','v_range']].to_numpy(float).T
            loc=(l-r)/np.maximum(w,1.5e-5)
            late=np.average(loc,weights=deg)-loc.mean()
            lag=g[cols].to_numpy(float)
            mean=lag.mean(0);x=np.ascontiguousarray((lag-mean)/np.sqrt((mean*(1-mean)).clip(.0001)))
            pair=products(u,v,x)
            # Randomly pair distinct stubs, allowing self-loops and repeated edges.
            sm=deg@x;ss=deg@(x*x);n=deg.sum()
            null=(sm*sm-ss)/(n*(n-1))
            def contrast(z):return z[0]-z[1:].mean()
            change=contrast(pair);degree=contrast(null)
            np.testing.assert_allclose([late,change,pair[0]],ref.loc[d,['analyst_late','analyst_change','analyst_sync']],atol=1.e-10,rtol=0)
            rows.append(dict(day=d,n=len(g),edges=len(u),late=late,sync=pair[0],past=pair[1:].mean(),change=change,degree=degree,excess=change-degree,
                delta_late=late-ref.loc[d,'analyst_late'],delta_change=change-ref.loc[d,'analyst_change']))
    a=pd.DataFrame(rows).set_index('day')
    assert a.index.tolist()==list(range(275))
    a.to_csv(D/'analyst.csv',float_format='%.17g')
    print(a[['n','edges','change','degree','excess','delta_change','delta_late']].agg(['min','max','mean','std']).T)
if __name__=='__main__':
    with threadpool_limits(1):rebuild()
