"""Daily return grid occupancy controls. Inputs omit outcomes and nonhistorical snapshots."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata
from scipy.stats import binom
from price_v14 import spacing
from threadpoolctl import threadpool_limits
D=Path("Results/V225")
def expect(K,h):
    p=1/(2*h+1)
    return -np.expm1((K+1)*np.log1p(-p))/(p*(K+1))
def rank(v):
    return (rankdata(v)-.5)/len(v)-.5
def center(v,b):
    return v-(np.bincount(b,weights=v)/np.bincount(b).clip(1))[b]
def day(g):
    assert 'label' not in g and g.date_enc.nunique()==1
    c,t,u,m=g[['feature013','feature011','up_lag0','feature012']].to_numpy(float).T
    good=(t!=0)&(c!=0)&(u>=0)
    flat=c[good&(u==0)].max()
    dx,align=spacing(c[good]-flat)
    ticks=np.rint((c-flat)/dx).astype(np.int64)
    assert align>.99
    live=good&(ticks!=0)&(abs(abs(ticks)-10000)>100)
    n=len(c)
    out={'n':n,'live':live.sum(),'align':align}
    tr=rank(t);rr=rank(c)
    def bins(v,k):return (k*(2*rankdata(v)-1)//(2*len(v))).astype(int)
    mb=bins(m,10)
    vol=center(tr,mb)
    for name,v in [('raw',tr),('size',vol)]:
        # Correlation of within-side squared market rank with turnover
        for s,f in [('lo',rr<0),('hi',rr>0)]:
            out[name+'_'+s]=-np.corrcoef(rr[f]**2,v[f])[0,1]
        out[name+'_asym']=out[name+'_lo']-out[name+'_hi']
        out[name+'_sym']=(out[name+'_lo']+out[name+'_hi'])/2
        out[name+'_x']=-np.corrcoef(rr**2,v)[0,1]
        out[name+'_bend']=np.mean((tr**2-tr.var())*np.sign(rr)*v)
    it=ticks[live];tv=tr[live];sg=np.sign(it)
    x,j,count=np.unique(it,return_inverse=True,return_counts=True)
    assert len(x)==len(np.unique(c[live]))
    actual=1/count[j]
    s=np.sign(tv);s-=s.mean()
    b=bins(c[live],20)
    def features(key,w):
        e=center(w,b)
        out[key+'H']=w.mean()+s@w/len(w)
        out[key+'A']=s@e/len(w)
        out[key+'C']=tv@e/len(w)
        out[key+'loss']=1-w.mean()
        out[key+'side']=(1-w)@sg/len(w)
        out[key+'tilt']=e@(tv*sg)/len(w)
    features('actual',actual)
    for h in [8,32,128]:
        u=np.sort(it)
        K=np.searchsorted(u,it+h,side='right')-np.searchsorted(u,it-h)-1
        assert np.all(K>=count[j]-1)
        w=expect(K,h)
        assert np.all((w>0)&(w<=1+1e-12))
        features('null'+str(h),w)
        features('excess'+str(h),1+actual-w)
        out['rate'+str(h)]=(count[j]-1).sum()/2
        out['mean'+str(h)]=K.sum()/(2*(2*h+1))
        out['pairs'+str(h)]=out['rate'+str(h)]-out['mean'+str(h)]
        for k in ['H','A','C','loss','side','tilt']:
            assert np.isclose(out['actual'+k],out['null'+str(h)+k]+out['excess'+str(h)+k]-(k=='H'),rtol=0,atol=1e-12)
    return out
def run():
    for h in (8,32,128):
        for K in (0,1,2,10,50,500):
            k=np.arange(K+1)
            np.testing.assert_allclose(expect(K,h),binom.pmf(k,K,1/(2*h+1))@(1/(1+k)),atol=1e-12,rtol=0)
    for split in ('Train','Validation'):
        a=pd.read_parquet(split+'.parquet',columns=['date_enc','feature013','feature011','up_lag0','feature012'])
        r=pd.DataFrame([dict(day=d,**day(g)) for d,g in a.groupby('date_enc')]).set_index('day')
        r.to_csv(D/(split+'.csv'),float_format='%.17g')
        print(split,r[['n','live','rate32','mean8','mean32','mean128']].sum())
        print((r[['actualloss','null32loss','excess32loss']].T*r.live).T.sum())
        print(r[['actualC','null32C','excess32C']].agg(['mean','std']))
if __name__=='__main__':
    with threadpool_limits(1):run()
