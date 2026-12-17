"""Calibrate scale on between-period fluctuations in the past. No label inputs."""
import pandas as pd
import numpy as np
from pathlib import Path
from lattice_v143 import load,inputs,read,OUT as GRID
OUT=Path('Results/V145')
def summarize(g):
    a,t,l,r,check=inputs(g)
    size=a.feature012.to_numpy(float)
    cap=size-size.min()+.004
    return dict(turn=np.median(t)+30,typical=(np.median(t)+30)*np.median(cap[t<=np.median(t)]),
                range=np.median(a.v_range.to_numpy(float)))
def make(split):
    f=pd.DataFrame([dict(date_enc=d,**summarize(g)) for d,g in load(split).groupby('date_enc')]).set_index('date_enc')
    z=read(GRID/(split+'.csv'))
    f=f.join(z[['low.div','turn.div','active.div','move.medabs']])
    assert np.isfinite(f.to_numpy()).all() and (f>0).all().all()
    f.to_csv(OUT/(split+'.csv'))
    return f
def forecast(f,origin,days):
    k=origin-1
    assert k-1<=min(248,min(days)-2)
    r={}
    betas={}
    for a in ['turn','turn.div','typical','active.div','range']:
        b='low.div' if a!='range' else 'move.medabs'
        x,y=np.log(f[[a,b]].to_numpy()).T
        X,Y=[z[:(k//10)*10].reshape(-1,10).mean(1) for z in (x,y)]
        X-=X.mean()
        beta=np.clip(X@Y/(X@X+.01*np.sum((x[:k]-x[:k].mean())**2)),-2,2)
        name='ratio.'+a
        betas[name]=beta
        r[name]=y[days]-beta*x[days]
    return pd.DataFrame(r,index=days),betas
if __name__=='__main__':
    from lattice_v143 import far,labels
    f=make('Train')
    p,n=labels('Train').to_numpy(float).T
    block=[]
    for origin in [50,100,150,200]:
        dates=np.arange(origin,250)
        h,b=forecast(f,origin,dates)
        val=far(h.to_numpy(),p[dates],n[dates])
        for a,w in zip(h.columns,val):block.append(dict(origin=origin,name=a,beta=b[a],far=w))
    t=pd.DataFrame(block)
    print(t.round(5).to_string(index=False))
    t.to_csv(OUT/'calibration.csv',index=False)

