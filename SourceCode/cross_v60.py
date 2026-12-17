"""Account for the integrated vs point difference. Descriptive only."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from integrate_v60 import CACHE,PRIMARY,transfer,ev,stock_loss,write

def run():
    rows=[]
    for tag in PRIMARY+["validation"]:
        with np.load(f'outputs/v21/{tag}.npz') as a:
            d,y=a['date'],a['label']
        with np.load(CACHE/(tag+'.npz')) as a:
            p,q=a['point'],a['integral']
        _,n=np.unique(d,return_counts=True)
        edges=np.r_[0,n.cumsum()]
        slices=[slice(i,j) for i,j in zip(edges,edges[1:])]
        def assign(rank,dist):
            return np.concatenate([transfer(rank[i],dist[i]) for i in slices])
        def report(s):
            r,_,_,_,_=ev.block_metrics(y,d,s)
            loss=np.mean([stock_loss(y[i],s[i]) for i in slices])
            sd=np.mean([s[i].std() for i in slices])
            return np.array([r['pooled'],r['daily'],loss,sd])
        a,b,c,e=map(report,[p,assign(q,p),assign(p,q),q])
        rank=((b-a)+(e-c))/2
        spread=((c-a)+(e-b))/2
        np.testing.assert_allclose(rank+spread,e-a)
        for j,metric in enumerate(['pooled','daily','loss','mean_sd']):
            rows.append(dict(period=tag,metric=metric,point=a[j],integral=e[j],total=e[j]-a[j],rank=rank[j],spread=spread[j]))
    write(rows,"cross_folds")
    t=pd.DataFrame(rows)
    t['period']=np.where(t.period=='validation','validation','train')
    g=t.groupby(['period','metric']).mean().reset_index()
    print(g.to_string(index=False))
    write(g,'cross')

if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
