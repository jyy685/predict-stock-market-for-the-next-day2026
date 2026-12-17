"""Is breadth extending to stocks with higher historical market exposure?"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
import dispersion_v12 as dm

FLAGS=[f"up_lag{i}" for i in range(5)]
KEYS=["date_enc","Stk_enc"]
HISTORY=KEYS+["feature012","up_lag0"]
OBS=KEYS+FLAGS
CONTROLS=["breadth","mean5","persistence",*dm.CORE]
OUT=Path("Results/V40")
RECORD=Path("experiments/relay_v40.json")
CACHE=Path("outputs/v40")
N_SHUFFLES=32
SEED=2026121540


@dataclass(frozen=True)
class Profile:
    stop:int
    columns:pd.Index
    mean:np.ndarray
    market:np.ndarray
    beta:np.ndarray
    group:np.ndarray
    weight:np.ndarray


def eligible(block,fields):
    if (set(block)!=set(fields) or block.duplicated(KEYS).any()
            or not np.isin(block[[name for name in fields if name in FLAGS]].to_numpy(),[-1,0,1]).all()):
        raise ValueError("Only predictors from the declared universe are permitted")


def fit(block,origin,draws=N_SHUFFLES):
    eligible(block,HISTORY)
    last=int(block.date_enc.max())
    if last>min(249,origin-2) or last<23 or origin>275:
        raise ValueError("Profile must end before the embargo")
    x=block.pivot(index="date_enc",columns="Stk_enc",values="up_lag0").sort_index(axis=1)
    np.testing.assert_array_equal(x.index,np.arange(last+1))
    cap=block.pivot(index="date_enc",columns="Stk_enc",values="feature012").reindex(columns=x.columns)
    size=cap.where(cap!=0).rank(axis=1,pct=True).mean().to_numpy()
    obs=x.to_numpy()
    valid=obs>=0
    y=np.where(valid,obs,0)
    market=y.sum(axis=1)/valid.sum(axis=1)
    n=valid.sum(axis=0)
    used=(n>=20)&np.isfinite(size)
    y,n,valid=y[:,used],n[used],valid[:,used]
    avg=y.sum(axis=0)/n
    common=(market[:,None]*valid).sum(axis=0)/n
    x0=valid*(market[:,None]-common)
    penalty=max(market.var(),1.0e-4)*40
    beta=((x0*(y-avg)).sum(axis=0)+penalty)/((x0**2).sum(axis=0)+penalty)
    size=size[used]
    group=np.floor(5*(rankdata(size)-.5)/len(size)).astype(int)
    rng=np.random.default_rng(SEED+origin)
    weights=np.empty((len(size),draws+1))
    for g in range(5):
        ix=np.flatnonzero(group==g)
        if len(ix)<2:
            raise ValueError("Need two or more historical votes per size group")
        z=2*(rankdata(beta[ix])-.5)/len(ix)-1
        weights[ix,0]=z
        for j in range(1,draws+1):
            weights[ix,j]=rng.permutation(z)
    return Profile(last,x.columns[used],avg,common,beta,group,weights)


def summarize(profile,observed):
    eligible(observed,OBS)
    if int(observed.date_enc.min())<profile.stop+2:
        raise ValueError("History reaches the requested date")
    data=observed.set_index(KEYS)[FLAGS].unstack("Stk_enc")
    a=np.stack([data[k].reindex(columns=profile.columns).to_numpy() for k in FLAGS],axis=1)
    x=a.reshape(-1,len(profile.beta))
    ok=x>=0
    valid=ok.sum(1)
    if not (valid>0).all():
        raise ValueError("Empty date or lag")
    breadth=(x==1).sum(axis=1)/valid
    expected=np.clip(profile.mean+(breadth[:,None]-profile.market)*profile.beta,0,1)
    surprise=np.where(ok,x-expected,0)
    out=np.zeros((len(x),profile.weight.shape[1]))
    for g in range(5):
        cols=profile.group==g
        observed=ok[:,cols]
        z=surprise[:,cols]
        w=profile.weight[cols]
        n=observed.sum(axis=1)
        if np.min(n)<1:
            raise ValueError("Empty comparison group")
        residual=np.where(observed,z-(z.sum(axis=1)/n)[:,None],0)
        num=residual@w
        den=observed@np.abs(w)
        out+=num/np.maximum(den,1e-8)/5
    out=out.reshape(len(data),5,-1)
    old=out[:,1:,:].mean(axis=1)
    columns=["relay"]+[f"random_{k:02d}" for k in range(1,profile.weight.shape[1])]
    df=pd.DataFrame(out[:,0,:]-old,columns=columns,index=data.index)
    df["today"]=out[:,0,0]
    df["history"]=old[:,0]
    df["profile_end"]=profile.stop
    df["count"]=valid.reshape(len(data),5)[:,0]
    return df


def history(validation=False):
    train=pd.read_parquet("Train.parquet",columns=[*OBS,"feature012"])
    all_obs=train[OBS]
    if validation:
        all_obs=pd.concat([all_obs,pd.read_parquet("Validation.parquet",columns=OBS)],ignore_index=True)
    starts=range(25,251 if validation else 250,25)
    fits={}
    pieces=[]
    for a in starts:
        fits[a]=fit(train.loc[train.date_enc<=a-2,HISTORY],a)
        subset=all_obs[all_obs.date_enc.between(a,a+24)]
        pieces.append(summarize(fits[a],subset))
    df=pd.concat(pieces).sort_index()
    if not ((df.index.to_numpy()-df.profile_end)>=2).all():
        raise ValueError("Profile not held out")
    return fits,all_obs,df,dm.table(validation)


def control(data,ref):
    cols=[data[c].to_numpy(float) for c in CONTROLS[:3]]
    cols.append(abs(cols[0]-.5))
    cols.extend(dm.empirical(data[c],ref[c]) for c in dm.CORE)
    return np.column_stack(cols)


def second_stage(day_x,train_signal,rate,day_q,query):
    if set(day_x)!=set(CONTROLS) or set(day_q)!=set(CONTROLS) or not day_x.index.equals(rate.index) or not train_signal.index.equals(rate.index) or not query.index.equals(day_q.index):
        raise ValueError("Context and signal dates must align, without labels")
    if rate.index.max()>min(249,day_q.index.min()-2) or rate.index.min()<25:
        raise ValueError("Invalid second-stage response horizon")
    x,q=control(day_x,day_x),control(day_q,day_x)
    mu=x.mean(0)
    sd=np.maximum(x.std(0),1.e-8)
    x,q=(x-mu)/sd,(q-mu)/sd
    y=rate.to_numpy()
    no_signal=Ridge(alpha=50.).fit(x,y).predict(q)
    fields=[k for k in train_signal if k in {"relay","today","history"} or k.startswith("random_")]
    raw=train_signal[fields].to_numpy()
    proj=Ridge(alpha=0.0,solver="svd").fit(x,raw)
    orth=raw-proj.predict(x)
    scale=np.maximum(orth.std(axis=0),1.e-8)
    z=orth/scale
    residual=(query[fields].to_numpy()-proj.predict(q))/scale
    beta=(z.T@(y-y.mean()))/((z*z).sum(0)+50.)
    delta=pd.DataFrame(np.clip(3*residual*beta,-.18,.18),columns=fields,index=query.index)
    alone=pd.DataFrame(dict(only_controls=no_signal,only_relay=no_signal+residual[:,fields.index("relay")]*beta[fields.index("relay")]),index=query.index)
    info=pd.DataFrame(dict(model=fields,slope=beta,sd=scale,raw_sd=raw.std(0),n=len(x),mean_abs=delta.abs().mean().to_numpy()))
    return delta,alone,info
