"""Post-submission sensitivity tests. No Test inputs or public scores."""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import market_v121 as m
from conditions_v122 import proposals

OUT=Path('Results/V123')
def pair(d,y,p):
    dates=np.unique(d)
    pos=[np.sort(p[(d==i)&(y==1)]) for i in dates]
    neg=[np.sort(p[(d==i)&(y==0)]) for i in dates]
    return np.array([[.5*(np.searchsorted(n,a,'left').sum()+np.searchsorted(n,a,'right').sum())
                       for n in neg] for a in pos])
def category(b):
    return np.select([b<.2,b>.8],['down','up'],default='mixed')
def run():
    rng=np.random.default_rng(1231216)
    h=m.history()
    prior=pd.read_csv('Results/V103/daily.csv').drop_duplicates('date_enc').set_index('date_enc')
    sums=[];null=[];pieces=[];single=[]
    for key,end in [('100',98),('150',148),('200',198),('validation',248)]:
        with np.load('outputs/v19/'+key+'.npz') as ar:
            d,y,b=ar['dates'],ar['label'],ar['both']
        days,idx=np.unique(d,return_inverse=True)
        x=h.loc[days]
        ref=h.loc[:end]
        s=m.signals(ref,x)
        pv={'V121':m.scores(b,d,s)['joint'],'V122':proposals(b,d,s,x)['only_tail']}
        n=len(days)
        p=np.bincount(idx,weights=y)
        q=np.bincount(idx)-p
        den=p.sum()*q.sum()
        risk=category(x.b)
        nextday=category(p/(p+q))
        a=pair(d,y,b)
        base=roc_auc_score(y,b)
        assert abs(a.sum()/den-base)<1e-11
        windows=np.array([np.isin(np.arange(n),np.arange(j,j+18)) for j in range(n-17)],float)
        sample=(rng.random((4096,n)).argsort(1).argsort(1)<18).astype(float)
        for name,v in pv.items():
            delta=pair(d,y,v)-a
            full=delta.sum()/den
            assert abs(roc_auc_score(y,v)-base-full)<1e-11
            assert not np.any(np.diag(delta))
            for style,w in [('consecutive18',windows),('random18',sample),('omit_one',1-np.eye(n))]:
                gain=((w@delta)*w).sum(1)/((w@p)*(w@q))
                sums.append(dict(key=key,name=name,mode=style,full=full,win=np.mean(gain>0),
                    avg=gain.mean(),minimum=gain.min(),q05=np.quantile(gain,.05),q95=np.quantile(gain,.95),maximum=gain.max()))
                if style=='omit_one':
                    for i,t in enumerate(days):
                        single.append(dict(key=key,name=name,day=t,current=risk[i],actual=nextday[i],
                            change=v[idx==i][0]-b[idx==i][0],without=gain[i],
                            share=(delta[i].sum()+delta[:,i].sum())/(2*den)))
            for split,g in [('current',risk),('actual',nextday)]:
                for i in range(n):
                    for j in range(i):
                        pieces.append(dict(key=key,name=name,split=split,group='+'.join(sorted((g[i],g[j]))),
                            delta=(delta[i,j]+delta[j,i])/den))
        print('pairs',key,flush=True)
        if key=='validation': continue
        z=prior.loc[days]
        np.testing.assert_allclose(z.main,x.mean4,atol=1e-12)
        for col in ['main','allpairs']+['null'+str(i) for i in range(99)]:
            f=x.copy()
            f['mean4']=z[col]
            shift=m.signals(ref,f).sync.to_numpy()*(risk!='mixed')
            raw=b+shift[idx]
            if col=='main': np.testing.assert_allclose(raw,pv['V122'],atol=1e-12)
            null.append(dict(key=key,source=col,delta=roc_auc_score(y,raw)-base,abs_shift=np.abs(shift[risk!='mixed']).mean()))
    tab=pd.DataFrame(sums)
    tab.to_csv(OUT/'windows.csv',index=False)
    pd.DataFrame(single).to_csv(OUT/'influence.csv',index=False)
    t=pd.DataFrame(pieces).groupby(['key','name','split','group']).delta.agg(['sum','size']).reset_index()
    t.to_csv(OUT/'pairs.csv',index=False)
    r=pd.DataFrame(null)
    r.to_csv(OUT/'placebo.csv',index=False)
    rates=r.groupby('source')[['delta','abs_shift']].mean()
    print(rates.loc[['main','allpairs']])
    placebo=rates.loc[rates.index.str.startswith('null')]
    print(placebo.mean(),(placebo.delta<rates.loc['main','delta']).sum())
    print(tab[tab.name=='V122'].round(5).to_string(index=False))
    print(t[t.name=='V122'].pivot(index=['split','group'],columns='key',values='sum').round(6).to_string())
if __name__=='__main__':
    with threadpool_limits(1): run()

