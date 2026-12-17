"""Align ranges of simultaneous, market-only signals. No label inputs."""
from pathlib import Path
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from state_v151 import data
from market_only_v138 import evaluate
from replay_v147 import distance
OUT=Path('Results/V153')
def build(f):
    def forecast(tag,days,origin,p,n):
        tr=f.iloc[:origin-1]
        assert tr.index.max()<=min(days.min()-2,248)
        x=f.loc[days]
        a,b=tr.span.quantile([.75,.95])
        w=((x.span.to_numpy()-a)/(b-a)).clip(0,1)
        mix=lambda z:z[:,0]*(1-w)+z[:,1]*w
        u=tr[['mirror','Q']].to_numpy()
        v=x[['mirror','Q']].to_numpy()
        iqr=lambda z:np.ptp(np.quantile(z,[.25,.75],axis=0),axis=0)
        c=np.median(u,axis=0)
        s=iqr(u)
        low=u[tr.span<=a]
        high=u[tr.span>a]
        loc=np.stack([np.median(low,axis=0),np.median(high,axis=0)])
        unit=np.stack([iqr(low),iqr(high)])
        index=np.array([0,1])
        y=v-loc[index,index]
        near=np.abs(tr.span.to_numpy()[None,:]-x.span.to_numpy()[:,None]).argsort(axis=1,kind='stable')[:,:int(np.ceil(len(u)/4))]
        ranks=[]
        for k in index:
            h=np.sort(u[:,k])
            ranks.append((np.searchsorted(h,v[:,k],'left')+np.searchsorted(h,v[:,k],'right'))/(2*len(h))-.5)
        result=pd.DataFrame(dict(original=mix((v-c)/s),center=mix(y/s),
             scaled=mix(2*y/(unit[index,index]+s)),local=mix((v-np.median(u[near],axis=1))/s),
             rank=mix(np.column_stack(ranks))),index=days)
        old=pd.read_csv('Results/V151/'+tag+'.csv',float_precision='round_trip')
        np.testing.assert_allclose(result.original,old['smooth.mirror_Q'],atol=1.e-12,rtol=0)
        return result
    return forecast
if __name__=='__main__':
    with threadpool_limits(1):
        evaluate(build(data()),OUT)
        distance(OUT)

