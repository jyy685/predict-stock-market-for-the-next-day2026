"""Effective two-dimensional diversity with translation-averaged cells."""
from pathlib import Path
import pandas as pd
import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits
from lattice_v143 import load,inputs,read,OUT as GRID
from market_only_v138 import evaluate
from replay_v147 import distance
OUT=Path('Results/V149')
@njit
def joint(t,l,b,wt,wl):
    assert t[0]<=t[-1]
    both=all_t=cross=0.
    for i in range(len(t)):
        for j in range(i-1,-1,-1):
            diff=t[i]-t[j]
            if diff>=wt:break
            r=1.-diff/wt
            all_t+=r
            z=abs(l[i]-l[j])
            if z>=wl:continue
            w=r*(1.-z/wl)
            both+=w
            if b[i]!=b[j]:cross+=w
    return both,all_t,cross
def measures(t,l,b,wt,wl):
    n=len(t)
    total=n*(n-1)/2
    hit,ht,opp=joint(t,l,b,wt,wl)
    c=np.bincount(l)
    hl=c@(c-1)*.5+sum((1-i/wl)*(c[i:]@c[:-i]) for i in range(1,wl))
    p=b.sum()*(n-b.sum())/total
    assert min(ht,hl,hit,p)>0
    return dict(area=total*wt*wl/hit,ind=total**2*wt*wl/(ht*hl),independence=ht*hl/(total*hit),
        sameT=wl*ht/hit,sameL=wt*hl/hit,mixed=opp/hit-p)
def snapshot(g,rng):
    a,t,l,r,c=inputs(g)
    order=np.argsort(t,kind='stable')
    t,l,b=t[order],l[order],a.up_lag0.to_numpy(int)[order]
    out={}
    for name,keep in [('all',np.ones(len(t),bool)),('low',t<=np.median(t))]:
        u,v,q=t[keep],l[keep],b[keep]
        for s in (4,8,16):
            z=measures(u,v,q,8*s,s)
            for k,y in z.items():
                if s==8 or k=='area':out[f'{name}{s}.'+k]=y
        vals=[joint(u,rng.permutation(v),q,64,8)[0] for _ in range(19)]
        out[name+'.shuffle']=len(u)*(len(u)-1)*256/np.mean(vals)
    return out
def run():
    rng=np.random.default_rng(149)
    fs=[]
    for split in ['Train','Validation']:
        f=pd.DataFrame([dict(date_enc=d,**snapshot(g,rng)) for d,g in load(split).groupby('date_enc')]).set_index('date_enc')
        f.to_csv(OUT/(split+'.csv'))
        fs.append(f)
    f=pd.concat(fs)
    evaluate(lambda tag,days,*_:f.loc[days],OUT)
    distance(OUT)
if __name__=='__main__':
    with threadpool_limits(1):run()

