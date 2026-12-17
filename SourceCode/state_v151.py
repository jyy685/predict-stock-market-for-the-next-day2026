"""Exploratory only: test whether extreme daily ranges require a signed signal."""
from pathlib import Path
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from market_only_v138 import evaluate
from replay_v147 import distance
from lattice_v143 import read
OUT=Path('Results/V151')
def data():
    def pair(folder,suffix=''):
        return pd.concat([read('Results/V'+str(folder)+'/'+s+suffix+'.csv') for s in ('Train','Validation')])
    a=pair(143)
    z=pair(146)
    v=pair(148)
    h=pair(148,'_audit')
    b=pair(135)
    f=pd.DataFrame(dict(mirror=z['w1.expected_cos'],move=np.log(a['move.medabs']),Q=np.log(v.Q),
            breadth=b['breadth.lag0'],span=h.span/1e5))
    assert f.index.tolist()==list(range(275)) and np.isfinite(f.to_numpy()).all()
    return f
def run():
    f=data()
    records=[]
    def forecast(tag,days,origin,p,n):
        train=f.iloc[:origin-1]
        assert train.index.max()<=min(days.min()-2,248)
        a,b,c=train.span.quantile([.75,.9,.95])
        x=f.loc[days]
        w=(x-train.median())/(train.quantile(.75)-train.quantile(.25))
        out={s:w[s] for s in ('move','Q','mirror','breadth')}
        for method,k in [('tail',(x.span>b).astype(float)),('absolute',(x.span>.05).astype(float)),
                          ('smooth',((x.span-a)/(c-a)).clip(0,1))]:
            records.append(dict(tag=tag,method=method,p75=a,p90=b,p95=c,mean=k.mean(),n=len(k)))
            for u,v in [('mirror','breadth'),('mirror','Q'),('move','breadth'),('move','Q'),('Q','breadth')]:
                out[method+'.'+u+'_'+v]=(1-k)*w[u]+k*w[v]
        return pd.DataFrame(out,index=days)
    evaluate(forecast,OUT)
    distance(OUT)
    pd.DataFrame(records).to_csv(OUT/'states.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(1):run()

