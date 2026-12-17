"""Identify branch utility on historical days; never used as an evaluation input."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from lattice_v143 import read,labels,auc,far
from state_v151 import data
from ties_v154 import extend
from verify_v136 import ref
OUT=Path('Results/V156')
def truth():
    return pd.concat([labels(s) for s in ('Train','Validation')]).to_numpy(float).T
def split(f,origin,days):
    a=f.iloc[:origin-1]
    assert a.index[-1]<=min(248,min(days)-2)
    return a,f.loc[days]
def branches(f,origin,days):
    a,b=split(f,origin,days)
    return tuple(extend(a[k].to_numpy(),b[k].to_numpy()) for k in ('mirror','Q'))
def weight(a,b):
    lo,hi=np.quantile(a,[.75,.95],axis=0)
    assert np.all(hi>lo)
    return np.clip((np.asarray(b)-lo)/(hi-lo),0,1)
def mix(m,q,w):
    if w.ndim==2:m,q=m[:,None],q[:,None]
    return (1-w)*m+w*q
def utility(ds,m,q,p,n):
    # Rows move from M to Q, columns average both possible comparison scores.
    pair=(p[:,None]*n[None,:]-n[:,None]*p[None,:])*(abs(ds[:,None]-ds[None,:])>=12)
    def compare(x):return (np.sign(x[:,None]-m)+np.sign(x[:,None]-q))*.25
    return ((compare(q)-compare(m))*pair).sum(1)
def choice(w,u):
    if w.ndim==1:w=w[:,None]
    wanted=(u>0)[:,None]
    mass=abs(u)/sum(abs(u))
    hard=mass@((w>.5)==wanted)
    loss=mass@abs(w-wanted)
    return hard,loss
def run():
    f=data()
    t=ref('long_early')
    ds=t.days
    m,q=branches(f,50,ds)
    w=weight(f.span.iloc[:49],f.span.loc[ds])
    z=mix(m,q,w)
    np.testing.assert_allclose(z,read('Results/V154/early.csv').interp,atol=1e-12,rtol=0)
    p,n=truth()
    p,n=p[ds],n[ds]
    u=utility(ds,m,q,p,n)
    a=pd.DataFrame(dict(M=m,Q=q,weight=w,score=z,up=p/n,utility=u/1.e6),index=ds)
    a.index.name='date_enc'
    a.to_csv(OUT/'days.csv')
    by=a.groupby(a.index//25).agg({'M':'median','Q':'median','weight':'mean','score':['mean','median'],'up':['mean','std']})
    by.columns=['M_med','Q_med','w_mean','pred_mean','pred_med','up_mean','up_sd']
    by['first']=by.index*25
    by.to_csv(OUT/'periods.csv',index=False)
    print(by.round(4).to_string())
    late=ds>=250
    mask=(abs(ds[:,None]-ds[None,:])>=12)&(late[:,None]!=late[None,:])
    b=t.wins[0][mask].sum()/t.den[mask].sum()
    diff=np.median(z[late])-np.median(z[~late])
    rows=[]
    for kind,s in [('M',m),('Q',q),('V154',z),('posthoc_location',z-diff*late)]:
        left=~late
        keep=mask & late[:,None]
        win=t.den*(.5+.5*np.sign(s[:,None]-s[None,:]))
        v=win[mask].sum()/t.den[mask].sum()
        rows.append(dict(name=kind,med_train=np.median(s[left]),med_valid=np.median(s[late]),
                  pred_later_above=np.mean((s[:,None]>s[None,:])[keep]),actual_later_above=np.mean(((p/n)[:,None]>(p/n)[None,:])[keep]),
                  auc=v,ref=b,diff=v-b))
    z=pd.DataFrame(rows)
    z.to_csv(OUT/'cross.csv',index=False)
    print(z.round(5).to_string(index=False))
    # A finite direct day replacement confirms the decision target, including ties.
    mask=abs(ds[:,None]-ds[None,:])>=12
    for i in [0,19,75,200,223]:
        def total(v):return (t.den*mask*(.5+.5*np.sign(v[:,None]-v[None,:]))).sum()
        val=0
        for x in [m,q]:
            s=x.copy()
            s[i]=q[i]
            v=total(s)
            s[i]=m[i]
            val+=(v-total(s))*.5
        assert abs(val-u[i])<1.e-6
if __name__=='__main__':
    with threadpool_limits(1):run()

