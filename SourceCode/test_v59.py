"""Check edge multiplicity, score aggregation, and brute force matching on 6 snapshots."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from bridge_v59 import COLS, LAGS, CAP, GROUPS, OUT, exposures, graph, R


def check():
    d=pd.read_csv(OUT/'daily.csv').set_index(['day','kind'])
    assert len(d)==500 and np.isfinite(d.values).all()
    fake=pd.read_csv(OUT/'placebo.csv')
    assert len(fake.columns)==R+2
    null=fake[fake.day>=100].drop(columns='day').groupby('kind').mean()
    summary=pd.read_csv(OUT/'summary.csv').set_index('kind')
    for k in GROUPS:
        table=d.xs(k,level='kind').loc[100:]
        np.testing.assert_allclose(summary.loc[k,'mean'],table.next_effect.mean())
        assert summary.loc[k,'n_beaten']==(null.loc[k]<table.next_effect.mean()).sum()
    raw=pq.ParquetFile('Train.parquet')
    rel=pq.ParquetFile('Relation.parquet',read_dictionary=['relation'])
    rng=np.random.default_rng(5944)
    rows=[]
    for t in [100,149,150,199,200,249]:
        frame=raw.read_row_group(t,columns=COLS,use_threads=False).to_pandas().sort_values('Stk_enc')
        x=frame.drop(columns='label')
        edges=rel.read_row_group(t,columns=['date_enc','relation','Stk_enc1','Stk_enc2'],use_threads=False)
        sector,src,dst,ctrl,unique,visible,sign,features,nshocks=exposures(x,edges)
        q=x.up_lag1.to_numpy().copy()
        q[q>=0]=1-q[q>=0]
        alt=exposures(x.assign(up_lag1=q),edges)
        for left,right in zip((sector,src,dst,ctrl,unique,visible,sign),alt[:7]):
            np.testing.assert_array_equal(left,right)
        _,_,adj,*_=graph(x,edges)
        observed=x[LAGS].to_numpy()
        current=observed[:,0]
        for name,mask in zip(GROUPS,[unique,~unique]):
            subset=rng.choice(np.flatnonzero(mask),size=200,replace=False)
            for i in subset:
                a,b,c=src[i],dst[i],ctrl[i]
                assert unique[i]==(adj[a,sector==sector[b]].sum()==1)
                if not visible[b]:
                    assert c==-1
                    continue
                feasible=np.flatnonzero((sector==sector[b])&visible&(current==current[b])&~adj[a])
                distance=abs(features[feasible]-features[b])/CAP
                valid=distance.max(1)<=1+1e-12
                if not valid.any():
                    assert c==-1
                else:
                    assert c in feasible[valid]
                    np.testing.assert_allclose(np.linalg.norm((features[c]-features[b])/CAP),
                                               np.linalg.norm(distance[valid],axis=1).min(),atol=1e-12)
            use=mask&(ctrl>=0)
            a,b,c=src[use],dst[use],ctrl[use]
            y=frame.label.to_numpy(float)
            diff=pd.Series(sign[a]*(y[b]-y[c]))
            calc=diff.groupby(a).mean().mean()
            np.testing.assert_allclose(calc,d.loc[(t,name),'next_effect'],atol=1e-11)
            assert len(a)==d.loc[(t,name),'pairs']
            rows.append(dict(day=t,kind=name,edges_sampled=len(subset),pairs=len(a),
                             max_abs_error=abs(calc-d.loc[(t,name),'next_effect'])))
    checks=pd.DataFrame(rows)
    checks.to_csv(OUT/'checks.csv',index=False)
    print(checks.to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        check()
