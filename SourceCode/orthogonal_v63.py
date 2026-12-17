"""Conditional contribution of the financial network, controlling ridge duplication."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from statement_v63 import OUT, CACHE, anchor, inputs, extend, FOLDS, block_metrics, predict


def run():
    names,maps=anchor(save=False)
    f,idx,edges,own=inputs(names)
    y=f.label.to_numpy(float)
    d=f.date_enc.to_numpy()
    source=pd.read_parquet(CACHE/'index.parquet')
    np.testing.assert_array_equal(source.sample_id,f.sample_id.iloc[edges[100]:])
    rows=[]
    for j,graph in enumerate(maps):
        name='real' if j==0 else 'fake'+str(j)
        x,_=extend(own,idx,edges,graph)
        for start in FOLDS:
            a,b,c=edges[[start-1,start,start+50]]
            z=np.column_stack([np.ones(c),own[:c]])
            g=x[:c,21:].astype(float)
            wt=np.repeat(1/np.diff(edges[:start]),np.diff(edges[:start]))/(start-1)
            rhs=wt[:,None]*z[:a]
            coef=np.linalg.pinv(rhs.T@z[:a],rcond=1e-11)@(rhs.T@g[:a])
            g-=z@coef
            sd=np.sqrt(wt@(g[:a]*g[:a]))
            g[:,sd<1e-5]=0
            err=np.max(abs(rhs.T@g[:a]))
            assert err<1e-7
            res=np.column_stack([own[:c],g])
            p=predict(res,y,edges,start)
            original=np.load(CACHE/'own.npy')[b-edges[100]:c-edges[100]]
            if j==0:
                np.testing.assert_array_equal(original,predict(own,y,edges,start))
                np.testing.assert_array_equal(np.load(CACHE/'real.npy')[b-edges[100]:c-edges[100]],predict(x,y,edges,start))
            r=block_metrics(y[b:c],d[b:c],p)[0]
            rows.append(dict(name=name,start=start,pooled=r['pooled'],daily=r['daily'],err=err,retained=(sd>=1e-5).sum()))
        print(name,flush=True)
    a=pd.DataFrame(rows)
    a.to_csv(OUT/'orthogonal.csv',index=False)
    print(a.groupby('name').mean())
    print(a[a.name=='real'])
if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()

