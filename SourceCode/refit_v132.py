"""Recreate earlier proposals on long chronological blocks, Train fits only."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.metrics import roc_auc_score
import shared_v47 as data
from shared_v47 import v
import reaction_v47 as cell
import integrate_v60 as m
from review_v131 import CACHE,variants,history,crossed,compare_matrix,get
from pair_market_v24 import aligned
from pathlib import Path
OUT=Path('Results/V132')
def cells(tr,fit,query,x,z):
    keys,day,xt,zt=tr
    n=fit-1
    a,b=np.zeros((720,7,7)),np.zeros((720,7))
    counts=[]
    y=keys.label.to_numpy(float)
    for sl in data.blocks(keys)[:n]:
        code=v.encode(zt[sl,:10])
        counts.append(v.cell_counts(code,y[sl]))
        aa,bb=cell.centered(code,xt[sl,-7:].astype(float),y[sl])
        a+=aa
        b+=bb
    beta=np.linalg.solve(a+.5*n*np.eye(7),b[...,None])[...,0]
    w,r=map(np.stack,zip(*counts))
    ids,future=query
    assert 'label' not in ids and future.index.min()>=fit
    des,_=v.context(day.iloc[:n],future)
    d=-.025*des[:,2]
    level=cell.estimate(w,r,des,n)
    alt=cell.estimate(w,r-d[:n,None],des,n)+d[n:,None]
    rows=[]
    for i,sl in enumerate(data.blocks(ids)):
        code=v.encode(z[sl,:10])
        u=x[sl,-7:].astype(float)
        rows.append(np.column_stack([v.lookup(level[i].clip(.001,.999),code),
                  cell.adjusted(level[i],beta,code,u),cell.adjusted(alt[i],beta,code,u)]))
    return dict(zip(['V45','V47','V52'],np.concatenate(rows).T))
def integral(tr,fit,day,ids,x,base):
    n=fit-1
    end=int(ids.date_enc.max())
    assert 'label' not in ids and ids.date_enc.min()>=fit
    hist=tr[0][tr[0].date_enc<n]
    stats=m.moments(hist,tr[2][:len(hist)])
    intercept=m.logit(stats[0].mean())
    coef=m.response(stats,n)
    df=day.iloc[:end+1].join(pd.read_parquet('outputs/market_v5/daily.parquet',
        columns=['dispersion5','date_enc'],filters=[('date_enc','<=',end)]))
    (k0,_),(k,_)=m.precision(df,tr[1].iloc[:n],stats[0],intercept)
    rows=[]
    for t,sl in zip(ids.date_enc.unique(),data.blocks(ids)):
        mu=m.expit(intercept+.4*np.mean(base[sl]))
        rows.append(m.scenario(x[sl],coef,mu,k0[0],k[t])[:,3])
    return np.concatenate(rows)
def run():
    tr=data.inputs()
    va=data.inputs('Validation')
    keys,day=[pd.concat([a,b],ignore_index=i==0) for i,(a,b) in enumerate(zip(tr[:2],va[:2]))]
    h=history()
    for fit,tag,a,b in [(100,'100',100,149),(250,'validation',250,274),(50,'early',50,274)]:
        d,y,base=aligned(tag,fit,a,b,keys)
        with np.load('outputs/v21/'+tag+'.npz') as src:
            individual=src['V19']
        subset=keys.date_enc.between(a,b)
        ids=keys.loc[subset,v.KEYS].reset_index(drop=True)
        x,z=[np.concatenate([tr[i][subset.iloc[:len(tr[0])].to_numpy()],va[i][subset.iloc[len(tr[0]):].to_numpy()]]) for i in [2,3]]
        days,n=np.unique(d,return_counts=True)
        bounds=np.r_[0,n.cumsum()]
        pos=np.add.reduceat(y,bounds[:-1]).astype(float)
        den=np.outer(pos,n-pos)
        pred=variants(individual,d,h.loc[days],h.loc[:fit-2])
        pred['V21']=base
        pred.update(cells(tr,fit,(ids,day.loc[a:b]),x,z))
        pred['V60_integral']=integral(tr,fit,day,ids,x,base)
        print(tag,'cells and integral ready',flush=True)
        with np.load(CACHE/f'set_{fit}.npz') as nets:
            pred['V49']=nets['set_prior']
            pred['V49_off']=nets['off_prior']
        for name,u in crossed(base,pred['V52'],bounds).items():
            if name!='dist21_rank52':pred['V55_'+name]=u
        if tag=='100':
            ref,names=get(tag)
        mats={}
        for name,p in pred.items():
            assert np.isfinite(p).all() and len(p)==len(y)
            w=compare_matrix(y,p,bounds)
            assert abs(w.sum()/den.sum()-roc_auc_score(y,p))<1e-11
            if tag=='100' and name in names:
                gap=abs((w-ref.wins[names.index(name)]).sum()/den.sum())
                print(tag,name,gap,flush=True)
                assert gap<1.e-6
            mats[name]=w
        np.savez_compressed(CACHE/('long_'+tag+'.npz'),days=days,den=den,keys=list(mats),wins=np.stack(list(mats.values())))
        print(tag,'saved',flush=True)
if __name__=='__main__':
    with threadpool_limits(1):run()

