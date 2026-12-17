"""Aggregate drawn samples of complete dates. No public score matching."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from geometry_v130 import context,plan,SCENES,assess
from review_v131 import get
from refit_v132 import OUT
from fast_v132 import subset_auc
def seq(n,k,rng):
    rows=[]
    while sum(map(len,rows))<2048:
        g=rng.integers(12,16,(4096,k-1))
        a=np.column_stack([np.zeros(4096,int),g.cumsum(1)])
        a=a[a[:,-1]<n]
        if len(a):rows.append(a+rng.integers(0,n-a[:,-1])[:,None])
    return np.concatenate(rows)[:2048]
def run():
    h=context()
    t,names=get('long_early')
    j=names.index('V122')
    rng=np.random.default_rng(13217)
    rows=[];checks=[];situations=[]
    for length,k in [(200,16),(225,18)]:
        g=t.subset(t.days<50+length)
        for scene in SCENES+['grid','sequential','tomorrow_tail']:
            if scene=='grid':
                ix=np.arange(length-12*(k-1))[:,None]+12*np.arange(k)
            elif scene=='sequential':ix=seq(length,k,rng)
            else:ix=plan(g.days,h,scene,k,seed=3217)
            assert (np.diff(ix,axis=1)>=12).all() and ix.max()<length
            sample=subset_auc(g,ix)
            delta=sample-sample[:,[j]]
            sample_days=g.days[ix]
            f=h.loc[g.days]
            situations.append(dict(k=k,scene=scene,draws=len(ix),unique=len(np.unique(ix,axis=0)),
                gap12=(np.diff(ix,axis=1)==12).mean(),validation=(sample_days>=250).sum(1).mean(),
                today=(np.abs(f.b.to_numpy()[ix]-.5)>.3).sum(1).mean(),
                next_tail=(np.abs(f.y.to_numpy()[ix]-.5)>.3).sum(1).mean(),
                wide=(f.span.to_numpy()[ix]>=f.span.quantile(.75)).sum(1).mean()))
            p=np.take_along_axis(ix,rng.random(ix.shape).argsort(1),axis=1)
            a=subset_auc(g,p[:,:5])
            b=subset_auc(g,p[:,5:])
            da=a-a[:,[j]]
            db=b-b[:,[j]]
            for i,name in enumerate(names):
                d=delta[:,i]
                rows.append(dict(k=k,scene=scene,name=name,auc=sample[:,i].mean(),gain=d.mean(),
                    win=(d>0).mean(),lo=np.quantile(d,.05),hi=np.quantile(d,.95),median=np.median(d),
                    flip=(da[:,i]*db[:,i]<0).mean(),win5=(da[:,i]>0).mean(),win_rest=(db[:,i]>0).mean()))
            u=sample[:,names.index('V49')]-sample[:,names.index('V49_off')]
            checks.append(dict(k=k,scene=scene,mean=u.mean(),win=(u>0).mean(),lo=np.quantile(u,.05),hi=np.quantile(u,.95)))
    pd.DataFrame(checks).to_csv(OUT/'attention.csv',index=False)
    pd.DataFrame(situations).to_csv(OUT/'designs.csv',index=False)
    r=pd.DataFrame(rows)
    r.to_csv(OUT/'draws.csv',index=False)
    v,n=get('long_validation')
    assert n==names
    q=v.complete()
    pi=np.column_stack(np.where(np.triu(np.ones((25,25)),12)))
    assert len(pi)==91
    p=subset_auc(v,pi)
    z=pd.DataFrame(dict(name=names,auc=q,validation=q-q[j],pair=(p-p[:,[j]]).mean(0),pairwin=(p>p[:,[j]]).mean(0))).set_index('name')
    for k in (16,18):
        f=r[(r.k==k)&r.scene.isin(SCENES)].groupby('name')
        z['gain'+str(k)]=f.gain.mean()
        z['min'+str(k)]=f.gain.min()
        z['win'+str(k)]=f.win.mean()
        z['flip'+str(k)]=f.flip.mean()
    z=z.sort_values('gain18',ascending=False)
    z.to_csv(OUT/'summary.csv')
    print(z[['gain16','min16','gain18','min18','win18','flip18','validation','pair']].round(5).to_string(),flush=True)
    # Disjoint evaluation segments of the same early fit, with a one-day gap.
    rows=[]
    for start,stop,k in [(100,249,12),(100,274,14),(125,274,12)]:
        tr=t.subset(t.days<=start-2)
        te=t.subset((t.days>=start)&(t.days<=stop))
        keys=[name for name in names if name!='V122']
        rows+=assess([tr],te,h,k,[names.index(i) for i in keys],[j]*len(keys),str(start)+'_'+str(stop),keys)
    w=pd.DataFrame(rows)
    w.to_csv(OUT/'future.csv',index=False)
    s=w[w.scene.isin(SCENES)].groupby(['method','target'])[['mae','regret','correct']].mean()
    s.to_csv(OUT/'future_summary.csv')
    print(s.groupby('method').mean().round(6).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()


