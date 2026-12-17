"""Rebuild early SNET from Train and split slow structure from daily network activity."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
OUT=Path("Results/V65")
PREFIXES=['sh','ind','ana']
def daily():
    cols=['date_enc','Stk_enc']
    raw=pd.read_parquet("Train.parquet",columns=cols+['label','feature013'])
    net=pd.read_parquet("Features/network_features.parquet",
        columns=cols+[p+'_'+f for p in PREFIXES for f in ['deg','nbr_chg','has_nbr']],
        filters=[('date_enc','<',250)])
    r=raw.merge(net,on=cols,validate="one_to_one",how="left")
    assert r.sh_deg.notna().all()
    g=r.groupby('date_enc')
    day=g.label.agg(['mean','size','sum'])
    for p in PREFIXES:
        day[p+'deg']=g[p+'_deg'].std()
        day[p+'coverage']=g[p+'_has_nbr'].mean()
        day[p+'move']=g[p+'_nbr_chg'].std()
        def corr(u):
            x=u[['feature013',p+'_nbr_chg']].to_numpy(float)
            x=x[np.isfinite(x).all(1)]
            return np.corrcoef(x.T)[0,1] if len(x)>50 and x[:,1].std()>0 else np.nan
        day[p+'res']=g.apply(corr,include_groups=False)
    return day

def standard(x,n):
    ref=x.iloc[:n]
    center=ref.median()
    scale=(ref.quantile(.75)-ref.quantile(.25))/1.349
    scale=scale.replace(0,np.nan).fillna(ref.std()).replace(0,1.)
    return ((x-center)/scale).clip(-5,5).fillna(0).to_numpy()

def predict(x,n,query,y):
    ref=x[:n]
    dist=((x[query,None,:]-ref[None,:,:])**2).sum(2)
    near=np.argsort(dist,axis=1)[:,:50]
    s=y[near].mean(1)
    return s,near

def metrics(score,y,n):
    w=np.outer(y,n-y)
    delta=np.subtract.outer(score,score)
    wins=((delta>0)+.5*(delta==0))*w
    far=abs(np.subtract.outer(np.arange(len(y)),np.arange(len(y))))>=12
    phase=np.arange(len(y))%12
    sparse=[]
    for c in range(12):
        mask=(phase==c)
        ix=np.ix_(mask,mask)
        sparse.append(wins[ix].sum()/w[ix].sum())
    return dict(auc=wins.sum()/w.sum(),far=wins[far].sum()/w[far].sum(),fixed12=np.mean(sparse))

def run():
    day=daily()
    day.to_csv(OUT/"network.csv")
    rows=[]
    days=[]
    rng=np.random.default_rng(651216)
    for start in [100,150,200,75,125,175,0]:
        n=start-1 if start else 99
        query=np.arange(start,start+50) if start else np.arange(150,250)
        train=logit(day["mean"].iloc[:n].to_numpy())
        top=standard(day[['shdeg','inddeg','anadeg','indcoverage','anacoverage']],n)
        act=standard(day[['shmove','indmove','anamove','shres','indres','anares']],n)
        z=np.column_stack([np.ones(len(day)),top])
        res=act-z@np.linalg.lstsq(z[:n],act[:n],rcond=1e-10)[0]
        checks={'full':np.column_stack([top,act]),'topology':top,'active':act,'residual':standard(pd.DataFrame(res),n),'recent':None}
        blocks=np.split(np.arange(n),np.arange(5,n,5))
        for rep in range(99):
            order=np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])
            temp=act.copy()
            temp[:n]=act[order]
            checks[f'null{rep}']=np.column_stack([top,temp])
        for name,x in checks.items():
            if x is None:
                ix=np.tile(np.arange(n-50,n),(len(query),1))
                score=np.full(len(query),train[-50:].mean())
            else:
                score,ix=predict(x,n,query,train)
            assert ix.max()<n<=query.min()-1
            wt=np.bincount(ix.ravel(),minlength=n)/ix.size
            info=metrics(score,day['sum'].to_numpy()[query],day['size'].to_numpy()[query])
            ov=((wt*ix.size)**2-wt*ix.size).sum()/(len(query)*(len(query)-1)*50)
            rows.append(dict(start=start,name=name,**info,age=np.mean(query[:,None]-ix),effective=1/(wt@wt),overlap=ov))
            if not name.startswith("null"):
                days.extend(dict(start=start,date_enc=d,name=name,score=s) for d,s in zip(query,score))
                expected=roc_auc_score((day['sum'].to_numpy()[query,None]>np.arange(day['size'].max()))[
                     np.arange(day['size'].max())<day['size'].to_numpy()[query,None]],np.repeat(score,day['size'].to_numpy()[query]))
                np.testing.assert_allclose(info['auc'],expected,atol=1e-10)
    t=pd.DataFrame(rows)
    t.to_csv(OUT/'folds.csv',index=False)
    pd.DataFrame(days).to_csv(OUT/'daily.csv',index=False)
    main=t[t.start.isin([100,150,200])]
    s=main.groupby("name").mean(numeric_only=True).drop(columns='start')
    s['shift']=t[t.start.isin([75,125,175])].groupby('name').auc.mean()
    s['frozen']=t[t.start==0].set_index('name').auc
    s['wins']=main.assign(win=main.auc>.5).groupby('name').win.sum()
    null=s[s.index.str.startswith('null')].auc.to_numpy()
    s['beats']=np.sum(s.auc.to_numpy()[:,None]>null,axis=1)
    s.to_csv(OUT/'summary.csv')
    print(s[~s.index.str.startswith('null')].round(6).to_string())
    print(main[main.name=='full'])
    np.testing.assert_allclose(s.loc['full',['auc','fixed12']],[.5009,.5110],atol=.000051)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
