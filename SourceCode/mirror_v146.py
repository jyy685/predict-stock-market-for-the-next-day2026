"""Separate exposure to magnitude and breadth from exact mirrored returns."""
import pandas as pd
import numpy as np
from pathlib import Path
from threadpoolctl import threadpool_limits
from lattice_v143 import inputs,load,lock
OUT=Path('Results/V146')
FIXED=['control.balance','control.center','control.skew','control.dispersion']
def mirror(v,w):
    k=(abs(v)-1)//w
    n=len(v)
    x=(v>0).sum()
    y=n-x
    full=np.bincount(k)
    a=np.bincount(k[v>0],minlength=len(full))
    b=full-a
    both=a@b
    c=full@(full-1)/(n*(n-1))
    expected=x*y*c
    xx=x+x*(x-1)*c
    yy=y+y*(y-1)*c
    assert abs(2*both+a@(a-1)+b@(b-1)-c*n*(n-1))<1.e-6
    return dict(cos=-both/np.sqrt(float(a@a)*(b@b)),expected_cos=-expected/np.sqrt(xx*yy),
        pairs=-both/(n*(n-1)),expected=-expected/(n*(n-1)),
        balanced=-both/(x*y),excess=-np.log((both+.5)/(expected+.5)),
        null=-c,energy=a@(a-1)/(x*(x-1))+b@(b-1)/(y*(y-1))-2*both/(x*y))
def snapshot(g):
    a,t,l,r,check=inputs(g)
    x=r-r[a.up_lag0.to_numpy()==0].max()
    v=x[(x!=0)&(abs(x)<15000)]
    z={}
    for w in (1,5,25,100):
        z.update({f'w{w}.'+k:val for k,val in mirror(v,w).items()})
    z['control.balance']=abs((v>0).mean()-.5)
    z['control.center']=abs(np.median(v))
    z['control.skew']=np.median(v[v>0])+np.median(v[v<0])
    z['control.dispersion']=np.median(abs(v))
    return z
def make(split):
    f=pd.DataFrame([dict(date_enc=d,**snapshot(g)) for d,g in load(split).groupby('date_enc')]).set_index('date_enc')
    f.to_csv(OUT/(split+'.csv'))
    print(f[['control.dispersion','control.balance','w1.cos','w1.expected_cos','w1.excess','w1.expected']].corr('spearman').round(3))
    return f
if __name__=='__main__':
    with threadpool_limits(1):
        f=make('Train')
        lock(f,OUT,FIXED+list(f.columns[:8])+['w'+str(w)+'.'+s for w in (5,25,100) for s in ('cos','expected_cos','excess','expected')])

