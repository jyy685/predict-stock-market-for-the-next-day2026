"""Within-snapshot controls for a changing market scale."""
from pathlib import Path
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from lattice_v143 import inputs,load,LAGS
from market_only_v138 import evaluate
from replay_v147 import distance
OUT=Path('Results/V150')
def effective(x):
    c=np.unique(x,return_counts=True)[1]
    return np.log((len(x)*(len(x)-1)+2)/(c@(c-1)+2))
def snapshot(g):
    a,t,l,r,c=inputs(g)
    x=r-r[a.up_lag0.to_numpy()==0].max()
    h=a[LAGS[1:]].to_numpy(float)
    ok=np.all(h>=0,axis=1)
    z=h.sum(1)
    m=abs(a.v_intra.to_numpy(float))
    groups={'small':abs(x)<=np.quantile(abs(x),.25),'body':m<=np.quantile(m,.25),
            'even':ok&(z==2),'mixed':ok&(z>0)&(z<4),'flat':x==0}
    d={}
    audit={}
    p,q=effective(l),effective(t)
    low=effective(l[t<=np.median(t)])
    for k,mask in groups.items():
        valid=mask.sum()>=10 and np.ptp(l[mask])>0
        audit[k]=mask.sum()
        audit[k+'_neutral']=int(not valid)
        v=effective(l[mask]) if valid else p
        u=effective(t[mask]) if valid else q
        d[k+'.liq']=p-v
        d[k+'.turn']=q-u
        d[k+'.joint']=(p-v)+(q-u)
        d[k+'.low']=(low-v)+(q-u) if valid else 0.
    return d,audit
def run():
    rows=[]
    audit=[]
    for split in ('Train','Validation'):
        for day,g in load(split).groupby('date_enc'):
            d,c=snapshot(g)
            rows.append(dict(date_enc=day,**d))
            audit.append(dict(date_enc=day,**c))
    f=pd.DataFrame(rows).set_index('date_enc')
    f.to_csv(OUT/'daily.csv')
    pd.DataFrame(audit).to_csv(OUT/'counts.csv',index=False)
    evaluate(lambda tag,days,*_:f.loc[days],OUT)
    distance(OUT)
if __name__=='__main__':
    with threadpool_limits(1):run()

