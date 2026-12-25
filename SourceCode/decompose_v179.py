"""Additive daily rank attribution, and contemporaneous reference variables."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from lattice_v143 import load,LAGS
D=Path('Results/V179')
def rank(x):return (rankdata(x)-.5)*2/len(x)-1
def std(x):return (x-x.mean())/x.std()
def corr(x,y):return np.mean(std(x)*std(y))
def bins(x,n=10):return np.floor(n*(x+1)/2).astype(int)
def aggregate(x,g,n=10):
    count=np.bincount(g,minlength=n)
    return np.bincount(g,x,minlength=n)/np.maximum(count,1)
def one(g):
    assert 'label' not in g and g.date_enc.nunique()==1
    r,t=[rank(g[k]) for k in ['feature013','feature011']]
    n=len(r);u=bins(t);v=bins(r)
    x=r*r
    a=-std(x)*std(t)/n
    S=a.sum()
    h=np.bincount(10*u+v,a,minlength=100).reshape(10,10)
    assert abs(h.sum()-S)<1e-13
    mu=aggregate(r,u);var=aggregate((r-mu[u])**2,u)
    level=-mu[u]**2*std(t)/x.std()/n
    spread=-var[u]*std(t)/x.std()/n
    remainder=a-level-spread
    side=(r>=0).astype(int)
    s=g.up_lag0.to_numpy()
    b=s[s>=0].mean()
    d=dict(S=S,level=level.sum(),spread=spread.sum(),remainder=remainder.sum(),b=b,
           odd=corr(r,t),magnitude=abs(corr(r,t)),odd_power=np.mean(mu[u]**2)/r.var(),
           lock=corr(r**2,t**2),dependence=0.,slope=corr(t,r**3),asym=-corr(r*abs(r),t),
           gradient=np.sqrt(np.mean(aggregate(std(x),u)[u]**2)),n=n)
    count=np.bincount(10*u+v,minlength=100).reshape(10,10)/n
    null=count.sum(axis=0)[None,:]*count.sum(axis=1)[:,None]
    d['dependence']=np.sqrt(((count-null)**2/(null+1e-20)).sum())
    for name,key in [('median',side),('positive',(s==1).astype(int))]:
        w=aggregate(x,key,2)[key]
        d[name+'_between']=-np.mean(std(t)*w)/x.std()
        d[name+'_within']=-np.mean(std(t)*(x-w))/x.std()
    for k in range(10):
        d[f't{k}']=h[k].sum()
        d[f'r{k}']=h[:,k].sum()
        d[f'm{k}']=mu[k];d[f'v{k}']=var[k]
    d['low']=a[t<-.4].sum();d['high']=a[t>.4].sum()
    d['middle']=S-d['low']-d['high']
    for k in ('all','low','mid','high'):
        mask=dict(all=np.ones(n,bool),low=t<-.4,mid=abs(t)<=.4,high=t>.4)[k]
        d['up_'+k]=(s[mask]==1).sum()/np.sum(s[mask]>=0)
        d['edge_'+k]=np.mean(abs(r[mask])>.8)
        d['right_'+k]=np.mean(r[mask]>.8)-np.mean(r[mask]<-.8)
    for label,z in [('same',t),('return',r)]:
        d['ties_'+label]=1-len(np.unique(z))/n
    lag=g[LAGS].to_numpy(float);ok=lag>=0
    a0=(lag==1).sum(0)/ok.sum(0)
    prev=lag[:,1:].clip(min=0).sum(1)/ok[:,1:].sum(1).clip(min=1)
    d['prior']=a0[1:].mean();d['pastabs']=abs(a0[1:]-.5).mean()
    d['persistent']=corr((prev-.5)**2,t)
    d['pastturn']=corr(prev,t)
    d['dayturn']=corr((s==1).astype(float),t)
    d['flipturn']=corr((lag[:,0]!=lag[:,1]).astype(float),t)
    d['size']=corr(rank(g.feature012),t)
    good=g.v_missing.eq(0).to_numpy()&(s>=0)&(g.feature011.to_numpy()!=0)&(g.feature013.to_numpy()!=0)
    assert good.mean()>.9
    rr,tt,rg,o,intd=[g[k].to_numpy(float)[good] for k in ('v_ret','feature011','v_range','v_gap','v_intra')]
    T=rank(tt);R=rank(rr);w=rank(rg)
    d['quality']=good.mean();d['retclean']=-corr(R*R,T)
    d['range']=-corr(w,T);d['span']=np.median(rg)
    d['gap']=-corr(rank(o)**2,T)
    d['intra']=-corr(rank(intd)**2,T)
    d['zero']=-corr(rank(abs(rr)),T)
    d['zero2']=-corr(((rank(abs(rr))+1)/2)**2,T)
    d['iqr']=np.ptp(np.quantile(rr,[.25,.75]))
    d['retAbs']=np.median(abs(rr))
    d['limit']=np.mean(abs(rr)>.095)
    d['sd']=rr.std()
    d['retmean']=rr.mean()
    d['turnspread']=np.ptp(np.quantile(tt,[.1,.9]))
    return d,h,count
def run():
    f=[];h=[];m=[]
    for name in ['Train','Validation']:
        for i,g in load(name).groupby('date_enc'):
            d,a,q=one(g)
            f.append(dict(day=i,**d));h.append(a);m.append(q)
    x=pd.DataFrame(f).set_index('day')
    assert x.index.tolist()==list(range(275)) and np.isfinite(x).all().all()
    np.testing.assert_allclose(x.S,-pd.read_csv('Results/V174/history.csv').S,atol=1e-13,rtol=0)
    for keys in [['level','spread','remainder'],['positive_between','positive_within'],['median_between','median_within'],['low','middle','high']]:
        np.testing.assert_allclose(x[keys].sum(axis=1),x.S,atol=1e-13,rtol=0)
    x.to_csv(D/'daily.csv')
    s=pd.DataFrame(dict(train=x.iloc[:250].mean(),val=x.iloc[250:].mean(),sd=x.iloc[:250].std(),rho=x.iloc[:250].corrwith(x.S.iloc[:250],method='spearman')))
    s['delta']=s.val-s.train
    s['fraction']=s.delta/s.delta.S
    s['shift']=s.delta/s.sd
    s.to_csv(D/'drift.csv')
    print(s.loc[['S','level','spread','remainder','positive_between','positive_within','low','middle','high','retclean','range','gap','intra','zero','zero2','iqr','span','dependence','odd_power','magnitude','persistent']].round(5).to_string())
    for k,y in [('mass',m),('contribution',h)]:
        p=np.array(y)
        for tag,j in [('train',p[:250].mean(0)),('val',p[250:].mean(0)),('delta',p[250:].mean(0)-p[:250].mean(0))]:
            pd.DataFrame(j,index=np.arange(1,11),columns=np.arange(1,11)).to_csv(D/(k+'_'+tag+'.csv'),index_label='turn')
    print(s.loc[[f't{k}' for k in range(10)]+[f'r{k}' for k in range(10)]].round(4).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()
