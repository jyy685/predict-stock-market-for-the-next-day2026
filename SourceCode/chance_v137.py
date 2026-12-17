"""Whole-date null controls for a single market variable."""
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from stat_v135 import FIXED,OUT as HIST,labels
from verify_v136 import inputs
OUT=Path('Results/V137')

@njit
def scan(order,end,p,n):
    a=np.empty((len(p),len(order)))
    for r in range(len(p)):
        den=p[r].sum()*(n[r]-p[r]).sum()
        for k in range(len(order)):
            v=neg=up=down=0.
            for j in range(order.shape[1]):
                t=order[k,j]
                up+=p[r,t]
                down+=n[r,t]-p[r,t]
                if end[k,j]:
                    v+=up*(neg+.5*down)
                    neg+=down
                    up=down=0.
            a[r,k]=v/den
    return a

@njit
def draws(x,p,n,ix,shuffle):
    z=np.zeros((len(ix),x.shape[1],2))
    for r in range(len(ix)):
        den=2*p[ix[r]].sum()*(n[ix[r]]-p[ix[r]]).sum()
        for i in range(ix.shape[1]):
            a,u=ix[r,i],shuffle[r,i]
            for j in range(i):
                b,v=ix[r,j],shuffle[r,j]
                w=(p[a]*n[b]-p[b]*n[a])/den
                s=(p[u]*n[v]-p[v]*n[u])/den
                for k in range(x.shape[1]):
                    sign=(1. if x[a,k]>x[b,k] else (-1. if x[a,k]<x[b,k] else 0.))
                    z[r,k,0]+=sign*w
                    z[r,k,1]+=sign*s
    return z+.5

def run():
    rng=np.random.default_rng(137)
    t=pd.read_csv(HIST/'search.csv')
    f=pd.concat([pd.read_csv(HIST/(s+'.csv'),index_col=0,float_precision='round_trip') for s in ('Train','Validation')])
    x=np.ascontiguousarray(f[t.field].to_numpy(float))
    assert np.isfinite(x).all() and np.array_equal(f.index,np.arange(275))
    pos,_,p,n=inputs()
    p,n=np.ascontiguousarray(p),np.ascontiguousarray(n)
    order=np.ascontiguousarray(x[:250].T.argsort(axis=1))
    v=np.take_along_axis(x[:250].T,order,axis=1)
    end=np.c_[v[:,:-1]!=v[:,1:],np.ones(len(v),bool)]
    rows=[]
    for block in (5,10):
        a=np.arange(250).reshape(-1,block)
        idx=np.vstack([a.ravel()]+[rng.permutation(a).ravel() for _ in range(499)])
        res=scan(order,end,p[idx],n[idx])
        np.testing.assert_allclose(res[0],t['all'],atol=1.e-12,rtol=0)
        for name,i in [('all',np.arange(len(t))),('eligible',np.where(t.eligible)[0])]:
            z=.5+abs(res[:,i]-.5).max(axis=1)
            rows.append(dict(block=block,group=name,observed=z[0],null50=np.median(z[1:]),
                null95=np.quantile(z[1:],.95),p_adjusted=(z>=z[0]).mean()))
    frame=pd.DataFrame(rows)
    print(frame.to_string(index=False),flush=True)
    frame.to_csv(OUT/'block.csv',index=False)
    with np.load('Results/V136/simulation.npz') as sim:
        dates,check,base=sim['days'],sim['auc'],sim['base']
    ix=rng.permuted(dates,axis=1)
    keep=[list(t.field).index(k) for k in FIXED]
    assert (np.diff(dates,axis=1)>=12).all()
    rows=[]
    for days,label in [(dates,'all18'),(ix[:,:5],'public5'),(ix[:,5:],'private13')]:
        a=draws(x,p,n,days,rng.permuted(days,axis=1))
        if label=='all18':
            for j,key in zip(keep,FIXED):
                i=pos.index[(pos.field==key)&(pos.sign==1)][0]
                np.testing.assert_allclose(a[:,j,0],check[:,i],atol=1.e-12,rtol=0)
        vals={k:a[:,j,:] for k,j in zip(FIXED,keep)}
        vals['best7']=a[:,keep].max(axis=1)
        vals['best_all_two_signs']=.5+abs(a-.5).max(axis=1)
        if label=='public5':
            public=a
        if label=='private13':
            w=np.arange(len(days))[:,None]
            j=np.arange(2)
            vals['public7_choice']=a[:,keep][w,public[:,keep].argmax(axis=1),j]
            key=abs(public-.5).argmax(axis=1)
            vals['public_all_choice']=.5+(a[w,key,j]-.5)*np.sign(public[w,key,j]-.5)
            for title,m,flag in [('fixed7',vals['public7_choice'],public[:,keep,0].max(axis=1)>=.69),
                    ('scan',vals['public_all_choice'],abs(public[:,:,0]-.5).max(axis=1)>=.19)]:
                print(title,'qualified',flag.sum(),'remaining avg',m[flag,0].mean(),'at69',(m[flag,0]>=.69).mean())
                pd.DataFrame(dict(qualified=flag,remainder=m[:,0])).to_csv(OUT/(title+'.csv'),index=False)
        for k,z in vals.items():
            rows.append(dict(panel=label,field=k,mean=z[:,0].mean(),at69=(z[:,0]>=.69).mean(),
                null_mean=z[:,1].mean(),null_at69=(z[:,1]>=.69).mean()))
    tab=pd.DataFrame(rows)
    tab.to_csv(OUT/'freq.csv',index=False)
    print(tab.round(5).to_string(index=False))
    print('V122 18',base.mean(),(base>=.69).mean())
if __name__=='__main__':run()

