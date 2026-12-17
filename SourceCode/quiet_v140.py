"""Turnover-conditioned concentration checks, using only labelled partitions."""
import numpy as np
import pandas as pd
from pathlib import Path
from threadpoolctl import threadpool_limits
from market_only_v138 import evaluate
from verify_v136 import ref,daily_draw,context,plan,labels,auc,SCENES
OUT=Path('Results/V140')
def snapshot(g,rng):
    g=g.sort_values('Stk_enc')
    a=g.feature014.to_numpy()
    t=g.feature011.to_numpy()
    def hhi(x):
        n=np.unique(x,return_counts=True)[1]
        return -(n@n)/len(x)**2
    z={str(q):hhi(a[t<=np.percentile(t,q)]) for q in (30,40,50,60,70)}
    i=t<=np.median(t)
    y=a[i]
    counts=np.unique(y,return_counts=True)[1]
    n=len(y)
    z['distinct']=len(counts)/n
    z['entropy']=-(counts/n)@np.log(counts/n)
    z['no_self']=-(counts@(counts-1))/(n*(n-1))
    good=(a!=0)&(t!=0)
    z['nonzero']=hhi(a[good&(t<=np.median(t[good]))])
    left,right=np.array_split(rng.permutation(y),2)
    z['half_a'],z['half_b']=hhi(left),hhi(right)
    for j in range(49):z['random'+str(j)]=hhi(rng.choice(a,n,replace=False))
    return z
def attr(f):
    t=ref('long_early')
    x=f.loc[t.days,'50'].to_numpy()
    delta=t.den*(.5+.5*np.sign(x[:,None]-x[None,:]))-t.wins[0]
    h=context()
    rows=[]
    for s in SCENES:
        ix=plan(t.days,h,s,18,seed=3217)
        v=ix[:,:,None],ix[:,None,:]
        den=t.den[v].sum((1,2))
        future=t.days>=250
        pair=future[:,None].astype(int)+future[None,:].astype(int)
        z={k:((delta*(pair==j))[v].sum((1,2))/den).mean() for j,k in enumerate(['train','cross','validation'])}
        z['total']=sum(z.values())
        for start in range(50,275,25):
            keep=(t.days<start)|(t.days>=start+25)
            cell=keep[:,None]&keep[None,:]
            z['drop'+str(start)]=((delta*cell)[v].sum((1,2))/(t.den*cell)[v].sum((1,2))).mean()
        rows.append(dict(scene=s,**z))
    z=pd.DataFrame(rows).set_index('scene')
    old=pd.read_csv(OUT/'scores.csv',index_col=0)
    np.testing.assert_allclose(z.total.mean(),old.loc['50','d18'],atol=1.e-12,rtol=0)
    z.to_csv(OUT/'parts.csv')
    print(z.mean().round(6))
    p,n=pd.concat([labels(k) for k in ['Train','Validation']]).to_numpy(float).T
    ix=plan(np.arange(250),h,'uniform',18,n=4096,seed=6140)
    a=daily_draw(f.to_numpy(),p,n,ix)
    hold=np.arange(250,275)
    loo=np.stack([auc(f.to_numpy()[i],p[i],n[i]) for i in [np.delete(hold,k) for k in range(25)]])
    u=pd.DataFrame(dict(only_train18=a.mean(0),at69=(a>=.69).mean(0),loo_min=loo.min(0),loo_max=loo.max(0)),index=f.columns)
    u.to_csv(OUT/'check.csv')
    print(u.iloc[:11].round(5))
    print('random',old.iloc[11:][['mean3','validation','d16','d18']].agg(['min','mean','max']))
def run():
    rows=[]
    rng=np.random.default_rng(140)
    for split in ['Train','Validation']:
        data=pd.read_parquet(split+'.parquet',columns=['date_enc','Stk_enc','feature011','feature014'])
        for t,g in data.groupby('date_enc'):rows.append(dict(date_enc=t,**snapshot(g,rng)))
    f=pd.DataFrame(rows).set_index('date_enc')
    assert f.index.tolist()==list(range(275))
    np.testing.assert_allclose(f['50'],pd.read_csv('Results/V139/diversity.csv',float_precision='round_trip').quiet,rtol=0,atol=0)
    evaluate(lambda tag,days,*_:f.loc[days],OUT)
    attr(f)
if __name__=='__main__':
    with threadpool_limits(1):run()

