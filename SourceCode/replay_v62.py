"""V62. Replay the old A1 sampling defect and change only the date lookup."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path("outputs/work").resolve()))
import pairwise_pooled_ranker as old
import market_evaluation as ev

OUT=Path("Results/V62")
CACHE=Path("outputs/v62")
SIZE=100000
SEED=20261208+SIZE
TRIO={"turn_iqr","chg_iqr","liq_sd"}
MODELS=["bug","fixed97","pooled","no_trio","no_net","row_logit"]

def features():
    tower=old.tower
    fields=["date_enc","Stk_enc"]
    net=pd.read_parquet("Features/network_features.parquet",columns=fields+tower.NET,
                         filters=[("date_enc","<",250)])
    raw=pd.read_parquet("Train.parquet",columns=fields+["sample_id",*tower.DAILY,*tower.LAGS,"label"])
    df=tower.add_row_features(raw.merge(net,how='left',on=fields,validate='1:1')).sort_values(fields).reset_index(drop=True)
    daily=pd.read_parquet("outputs/work/day_features_full.parquet",filters=[("__index_level_0__","<",250)],
                  columns=[c for c in old.DAY_COLS if c!="breadth_decay"]).sort_index()
    assert df.sample_id.is_unique and df.label.isin([0,1]).all()
    np.testing.assert_array_equal(daily.index,np.arange(250))
    np.testing.assert_array_equal(df.date_enc.unique(),daily.index)
    assert len(tower.row_feature_list(df))==56 and daily.shape==(250,28)
    return df,tower.row_feature_list(df),daily

def repaired(pos_by_day,neg_by_day,days,rng):
    p=np.array([len(pos_by_day[d]) for d in days],float)
    n=np.array([len(neg_by_day[d]) for d in days],float)
    i=rng.choice(len(days),size=SIZE,p=p/p.sum())
    j=rng.choice(len(days),size=SIZE,p=n/n.sum())
    cross=rng.random(SIZE)<.97
    hit=cross&(i==j)
    if hit.any():
        j[hit]=(j[hit]+rng.integers(1,len(days),size=hit.sum()))%len(days)
    w=p*n
    i[~cross]=j[~cross]=rng.choice(len(days),size=(~cross).sum(),p=w/w.sum())
    pos=np.empty(SIZE,np.int64)
    neg=np.empty_like(pos)
    for di,d in enumerate(days):
        sel=np.flatnonzero(i==di)
        negsel=np.flatnonzero(j==di)
        pos[sel]=rng.choice(pos_by_day[d],size=len(sel))
        neg[negsel]=rng.choice(neg_by_day[d],size=len(negsel))
    return pos,neg,cross

def train_pair(x):
    def loss(w):
        v=x@w
        return np.logaddexp(0.,-v).mean()+.5*w@w, w-x.T@expit(-v)/len(x)
    fit=minimize(loss,np.zeros(x.shape[1]),method="L-BFGS-B",jac=True,options={"maxiter":300})
    assert fit.success
    return fit.x

def logistic(r,d,idx,y):
    def loss(w):
        a,b,c=w[:r.shape[1]],w[r.shape[1]:-1],w[-1]
        t=r@a+(d@b)[idx]+c
        z=expit(t)-y
        grad=np.r_[r.T@z,d.T@np.bincount(idx,weights=z),z.sum()]/len(y)
        return np.mean(np.logaddexp(0.,t)-y*t)+.5*w[:-1]@w[:-1],grad+np.r_[w[:-1],0.]
    fit=minimize(loss,np.zeros(1+r.shape[1]+d.shape[1]),method="L-BFGS-B",jac=True,options={"maxiter":300})
    assert fit.success
    return fit.x[:-1],fit.x[-1]

def run():
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True,parents=True)
    df,row,day=features()
    print("Loaded",len(df),len(row),day.shape,flush=True)
    meta,records,samples,coef=[],[],[],[]
    for start in [100,150,200]:
        fit=df[df.date_enc<=start-2]
        test=df[df.date_enc.between(start,start+49)]
        dr=day.iloc[:start-1]
        z=old.standardise(day.iloc[:start+50],dr).to_numpy()
        r=old.standardise(fit[row],fit[row]).to_numpy()
        x=old.standardise(test[row],fit[row]).to_numpy()
        idx=fit.date_enc.to_numpy()
        dates=test.date_enc.to_numpy()
        y=fit.label.to_numpy()
        target=test.label.to_numpy()
        past=dr.index.to_numpy()
        a,b=({d:np.flatnonzero((idx==d)&(y==label)) for d in past} for label in (1,0))
        nf=len(row)
        columns=row+list(dr.columns)
        net=[c.startswith(('ana_','sh_','ind_','nbr_')) for c in columns]
        assert sum(net)==43
        for seed in [SEED,SEED+1,SEED+2]:
            print(start,seed,flush=True)
            pairs={}
            pairs['bug']=old.sample_pairs(a,b,past,SIZE,.97,np.random.default_rng(seed))
            p,q,cross=repaired(a,b,past,np.random.default_rng(seed))
            np.testing.assert_array_equal(idx[p]!=idx[q],cross)
            assert not (idx[pairs['bug'][0]]!=idx[pairs['bug'][1]]).any()
            np.testing.assert_array_equal(idx[pairs['bug'][0]],idx[p])
            pairs['fixed97']=(p,q)
            rng=np.random.default_rng(seed)
            pairs['pooled']=tuple(rng.choice(np.flatnonzero(y==k),size=SIZE) for k in [1,0])
            wins,scores={},{}
            for name in MODELS:
                bias=0.
                if name=="row_logit":
                    if seed!=SEED: continue
                    w,bias=logistic(r,z[:start-1],idx,y)
                    n_cross=np.nan
                else:
                    p,q=pairs.get(name,pairs["pooled"])
                    assert (y[p]==1).all() and (y[q]==0).all()
                    n_cross=(idx[p]!=idx[q]).sum()
                    keep=np.ones(len(columns),bool)
                    if name=="no_net": keep=~np.array(net)
                    if name=="no_trio": keep=np.array([c not in TRIO for c in columns])
                    design=np.hstack([r[p]-r[q],z[idx[p]]-z[idx[q]]])
                    w=np.zeros(len(columns))
                    w[keep]=train_pair(design[:,keep] if not keep.all() else design)
                    del design
                s=x@w[:nf]+z[dates]@w[nf:]+bias
                scores[name]=s
                met,win,den,levels,_=ev.block_metrics(target,dates,s)
                wins[name]=win
                far=np.abs(np.subtract.outer(np.arange(50),np.arange(50)))>=12
                day_share=abs(w[nf:]).sum()/abs(w).sum()
                records.append(dict(start=start,seed=seed,model=name,n_cross=n_cross,day_share=day_share,
                                     pooled=met['pooled'],daily=met['daily'],sparse=met['sparse12'],
                                     far=win[far].sum()/den[far].sum()))
                if seed==SEED:
                    coef.extend(dict(start=start,model=name,field=c,weight=a) for c,a in zip(columns,w))
                    if name=="bug": assert day_share==0
            if seed==SEED:
                np.savez_compressed(CACHE/f"{start}.npz",date=dates,label=target,**scores)
                for m,ref in [('fixed97','bug'),('pooled','row_logit'),('pooled','no_net'),('pooled','no_trio')]:
                    _,draw=ev.paired_tests(dict(base=wins[ref],new=wins[m]),den,start)
                    samples.append(dict(start=start,model=m,ref=ref,draw=draw['new']))
        t=pd.DataFrame(records)
        t.to_csv(OUT/'folds.csv',index=False)
        print(t[(t.start==start)&(t.seed==SEED)].round(6).to_string(index=False),flush=True)
    pd.DataFrame(coef).to_csv(OUT/'coefficients.csv',index=False)
    for (name,ref),g in pd.DataFrame(samples).groupby(['model','ref']):
        lo,hi=np.quantile(np.mean(np.stack(g.draw),axis=0),[.025,.975])
        u=t[t.model==name].pivot(index="start",columns="seed",values="pooled")
        v=t[t.model==ref].pivot(index="start",columns="seed",values="pooled")
        delta=(u.sub(v[SEED],axis=0) if ref=="row_logit" else u-v)
        meta.append(dict(model=name,reference=ref,delta=delta[SEED].mean(),lo=lo,hi=hi,
                         wins=(delta[SEED]>0).sum(),min_seed=delta.mean().min(),max_seed=delta.mean().max()))
    pd.DataFrame(meta).to_csv(OUT/'paired.csv',index=False)
    print(pd.DataFrame(meta).to_string(index=False))
    g=t.groupby(['seed','model']).mean().drop(columns='start')
    g.to_csv(OUT/'summary.csv')
    print(g.round(6).to_string())

if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()

