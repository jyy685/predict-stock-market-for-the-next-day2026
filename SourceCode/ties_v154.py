"""Continuous extensions of a training percentile with a frozen amplitude rule."""
from pathlib import Path
from scipy.special import expit
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from state_v151 import data
from market_only_v138 import evaluate
from replay_v147 import distance
OUT=Path('Results/V154')
def extend(x,v):
    u,count=np.unique(x,return_counts=True)
    h=(np.cumsum(count)-count*.5)/len(x)
    r=np.interp(v,u,h)
    s=np.ptp(np.quantile(x,[.25,.75]))
    below=v<u[0]
    above=v>u[-1]
    r[below]=h[0]*np.exp((v[below]-u[0])/s)
    r[above]=1-(1-h[-1])*np.exp((u[-1]-v[above])/s)
    return r-.5
def build(f):
    def forecast(tag,days,origin,p,n):
        tr=f.iloc[:origin-1]
        assert tr.index.max()<=min(248,days.min()-2)
        z=f.loc[days]
        a,b=tr.span.quantile([.75,.95])
        w=np.clip((z.span.to_numpy()-a)/(b-a),0,1)
        x=tr[['mirror','Q']].to_numpy()
        v=z[['mirror','Q']].to_numpy()
        def mix(h):return h[:,0]*(1-w)+h[:,1]*w
        d=(v-np.median(x,axis=0))/np.ptp(np.quantile(x,[.25,.75],axis=0),axis=0)
        # The same daily inputs and the same training prefix generated the V153 ranks.
        r=read('Results/V153/'+tag+'.csv')['rank'].to_numpy()
        y=r+1.e-9*np.arctan(mix(d))
        order=np.argsort(r)
        assert np.all(np.diff(y[order])[np.diff(r[order])>0]>0)
        return pd.DataFrame(dict(rank=r,tiebreak=y,cauchy=mix(np.arctan(2*d)/np.pi),
           logistic=mix(expit(2*np.log(3)*d)-.5),
           interp=mix(np.column_stack([extend(x[:,j],v[:,j]) for j in (0,1)]))),index=days)
    return forecast
from lattice_v143 import read
if __name__=='__main__':
    with threadpool_limits(1):
        evaluate(build(data()),OUT)
        distance(OUT)

