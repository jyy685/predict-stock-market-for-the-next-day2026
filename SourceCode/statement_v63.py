"""V63 financial statement shape peer experiment. Train-only, from repository root."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
from market_evaluation import block_metrics,quadratic

OUT=Path('Results/V63')
CACHE=Path('outputs/v63')
SEED=2026121663
K=12
FOLDS=(100,150,200)
F=lambda i:f'feature{i:03}'

def anchor(save=True):
    cols=[F(i) for i in range(15,343)]
    g=pd.read_parquet('Train.parquet',columns=['Stk_enc',F(12),*cols],filters=[('date_enc','==',0)],use_threads=False).sort_values('Stk_enc')
    names=pd.Index(g.Stk_enc)
    assert names.is_unique
    x=g[cols].to_numpy(float)
    good=np.ptp(x,axis=0)>0
    x=x[:,good]
    count=(x!=0).sum(1)
    z=rankdata(np.where(x==0,np.nan,x),axis=0,nan_policy='omit')/(x!=0).sum(0)
    z=np.nan_to_num(z-np.nan_to_num(z).sum(1,keepdims=True)/count[:,None].clip(1))
    norm=np.linalg.norm(z,axis=1)
    z/=norm[:,None].clip(1e-12)
    sim=z.astype(np.float32)@z.astype(np.float32).T
    np.fill_diagonal(sim,-np.inf)
    sim[:,norm==0]=-np.inf
    peer=np.argpartition(-sim,K-1,axis=1)[:,:K]
    eligible=norm>0
    assert np.all(peer!=np.arange(len(g))[:,None])
    np.testing.assert_allclose(sim[0,peer[0]].sum(),np.sort(sim[0])[-K:].sum(),rtol=1e-6)
    size=((rankdata(g[F(12)])-.5)/len(g)*10).astype(int)
    avail=((rankdata(count)-.5)/len(g)*5).astype(int)
    group=size*5+avail
    rng=np.random.default_rng(SEED)
    maps=[]
    for j in range(10):
        perm=np.arange(len(g))
        if j:
            for t in np.unique(group):
                ix=np.flatnonzero(group==t)
                perm[ix]=rng.permutation(ix)
        assert np.array_equal(group[perm],group)
        row=perm[np.flatnonzero(eligible)].repeat(K)
        col=perm[peer[eligible]].ravel()
        graph=csr_matrix((np.ones(len(row),dtype=np.float32),(row,col)),shape=(len(g)+1,len(g)+1))
        assert not graph.diagonal().any() and graph.nnz==len(row)
        if j:
            np.testing.assert_array_equal(np.sort(graph.sum(0).A1),np.sort(maps[0].sum(0).A1))
        maps.append(graph)
    if save: pd.DataFrame([dict(stocks=len(g),valid_shapes=eligible.sum(),variables=good.sum(),
       nonzero_median=np.median(count),groups=len(np.unique(group)),edges=maps[0].nnz)]).to_csv(OUT/'anchor.csv',index=False)
    return names,maps

def inputs(names):
    lag=[f'up_lag{i}' for i in range(5)]
    cols=[F(i) for i in (1,2,3,11,12,13,14,7,8,9,10)]
    keys=['date_enc','Stk_enc','sample_id','label']
    f=pd.read_parquet('Train.parquet',columns=keys+cols+lag,use_threads=False).sort_values(keys[:2]).reset_index(drop=True)
    assert f.sample_id.is_unique and not f.duplicated(keys[:2]).any() and f.label.isin([0,1]).all()
    assert np.array_equal(f.date_enc.unique(),np.arange(250))
    idx=names.get_indexer(f.Stk_enc)
    idx[idx<0]=len(names)
    bounds=np.r_[0,f.groupby('date_enc').size().cumsum().to_numpy()]
    own=np.empty((len(f),21),np.float32)
    x=f[cols].to_numpy(float)
    u=f[lag].to_numpy(float)
    for a,b in zip(bounds,bounds[1:]):
        v=x[a:b]
        z=np.where(v==0,np.nan,v)
        ranks=(rankdata(z,axis=0,nan_policy='omit')-.5)/np.isfinite(z).sum(0).clip(1)-.5
        value=np.nansum(ranks[:,7:],axis=1)/np.isfinite(ranks[:,7:]).sum(1).clip(1)
        own[a:b]=np.column_stack([np.nan_to_num(ranks),v[:,7:]==0,np.where(u[a:b]<0,0,u[a:b]-.5),value])
    return f[keys],idx,bounds,own

def extend(own,idx,bounds,graph):
    # Rank of change, turnover, relative valuation and today's signed up indicator
    obs=own[:,[5,3,20,15]].astype(np.float32)
    feat=np.empty((len(own),12),dtype=np.float32)
    errors=[]
    for d,(a,b) in enumerate(zip(bounds,bounds[1:])):
        row=idx[a:b]
        x=obs[a:b]
        buf=np.zeros((graph.shape[0],5),dtype=np.float32)
        buf[row,:4]=x
        buf[row,4]=1
        co=(graph@buf)[row]
        valid=co[:,4]>0
        peer=co[:,:4]/co[:,4:].clip(1)
        residual=(x-peer)*valid[:,None]
        feat[a:b]=np.column_stack([peer,residual,residual[:,0]*x[:,1],residual[:,0]*peer[:,2],
                                    residual[:,2]*x[:,0],residual[:,2]*np.abs(residual[:,0])])
        errors.append((valid.mean(),np.mean(residual[valid,0]**2),np.mean(x[valid,0]**2)))
    return np.column_stack([own,feat]),np.array(errors)

def predict(x,y,edges,start):
    a,b,c=edges[[start-1,start,start+50]]
    weights=np.repeat(1/np.diff(edges[:start]),np.diff(edges[:start]))/(start-1)
    assert len(weights)==a
    train=x[:a].astype(float)
    center=weights@train
    train-=center
    scale=np.sqrt(weights@(train**2)).clip(1e-6)
    train/=scale
    p=weights@y[:a]
    gram=(weights[:,None]*train).T@train
    coef=np.linalg.solve(gram+.1*np.eye(len(scale)),train.T@(weights*(y[:a]-p)))
    return (p+(x[b:c]-center)@(coef/scale)).clip(.001,.999)

def run():
    OUT.mkdir(exist_ok=True,parents=True)
    CACHE.mkdir(exist_ok=True,parents=True)
    names,maps=anchor()
    f,idx,edges,own=inputs(names)
    y=f.label.to_numpy(float)
    dates=f.date_enc.to_numpy()
    test=f.loc[f.date_enc>=100,['sample_id','date_enc','Stk_enc']].copy()
    test.to_parquet(CACHE/'index.parquet',index=False)
    rng=np.random.default_rng(SEED+1)
    boot=[]
    for _ in FOLDS:
        b=np.zeros((2000,50))
        inds=(rng.integers(50,size=(2000,10,1))+np.arange(5))%50
        np.add.at(b,(np.arange(2000)[:,None],inds.reshape(-1,50)),1)
        boot.append(b)
    base={}
    rows=[]; summary=[]; day_rows=[]; draws={}
    for j,name in enumerate(['own','real']+[f'fake{i}' for i in range(1,10)]):
        x,diagnostic=(own,None) if j==0 else extend(own,idx,edges,maps[j-1])
        preds=[]
        agg=[]
        for key,start in enumerate(FOLDS):
            a,b=edges[[start,start+50]]
            pred=predict(x,y,edges,start)
            preds.append(pred)
            metrics,wins,den,_,daily=block_metrics(y[a:b],dates[a:b],pred)
            if j==0:base[key]=wins,daily
            diff=wins-base[key][0]
            dd=daily-base[key][1]
            m=boot[key]
            agg.append(np.column_stack([quadratic(m,diff)/quadratic(m,den),m@dd/50]))
            far=np.abs(np.subtract.outer(np.arange(50),np.arange(50)))>=12
            r=dict(name=name,start=start,fit_end=start-2,pooled=metrics['pooled'],daily=metrics['daily'],
                     sparse12=metrics['sparse12'],far=wins[far].sum()/den[far].sum(),gain=diff.sum()/den.sum(),gain_daily=dd.mean())
            for k,day in enumerate(range(start,start+50)):
                v=dict(name=name,date_enc=day,daily=daily[k],delta=dd[k])
                if j:v.update(dict(zip(['coverage','mse','zero_mse'],diagnostic[day])))
                day_rows.append(v)
            rows.append(r)
        np.save(CACHE/(name+'.npy'),np.concatenate(preds))
        t=pd.DataFrame(rows[-3:])
        draws[name]=np.mean(agg,axis=0)
        lo,hi=np.quantile(draws[name],[.025,.975],axis=0)
        r=dict(name=name,**t[['pooled','daily','sparse12','far','gain','gain_daily']].mean().to_dict(),
            low=lo[0],high=hi[0],daily_low=lo[1],daily_high=hi[1],daily_won=(t.gain_daily>0).sum())
        if j:r.update(rmse=np.sqrt(diagnostic[100:,1].mean()),coverage=diagnostic[100:,0].mean(),
                      zero_rmse=np.sqrt(diagnostic[100:,2].mean()))
        summary.append(r)
        print(name,r['pooled'],r['daily'],flush=True)
        del x
    pd.DataFrame(rows).to_csv(OUT/'folds.csv',index=False)
    g=pd.DataFrame(summary)
    g.to_csv(OUT/'summary.csv',index=False)
    pd.DataFrame(day_rows).to_csv(OUT/'daily.csv',index=False)
    fake=g.iloc[2:]
    real=g.iloc[1]
    lo,hi=np.quantile(draws['real']-np.mean([draws[k] for k in fake.name],axis=0),[.025,.975],axis=0)
    result=dict(rmse_fake=fake.rmse.mean(),pooled_fake=fake.pooled.mean(),daily_fake=fake.daily.mean(),
        delta=real.pooled-fake.pooled.mean(),low=lo[0],high=hi[0],delta_daily=real.daily-fake.daily.mean(),
        daily_low=lo[1],daily_high=hi[1],beats_pooled=(real.pooled>fake.pooled).sum(),
        beats_daily=(real.daily>fake.daily).sum(),
        qualified=real.rmse<fake.rmse.mean() and real.pooled>g.drop(1).pooled.max() and
        real.daily>g.drop(1).daily.max() and real.daily_won>=2)
    print(result)
    pd.DataFrame([result]).to_csv(OUT/'check.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()


