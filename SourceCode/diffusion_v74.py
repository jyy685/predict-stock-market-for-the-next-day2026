"""V74. Signed diffusion gap between industry, analyst and shareholder exposures."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from retrieval_v65 import metrics

OUT=Path("Results/V74")
LAGS=[f"up_lag{k}" for k in range(5)]
BASE=["B","dist","week","balance","coverage"]
STRONG=BASE+["industry"]
MAIN=["100","150","200"]
SHIFTS=["75","125","175"]
REPS=99
SEED=741216


def snapshot(day):
    assert "label" not in day and day.date_enc.nunique()==1
    lag=day[LAGS].to_numpy(float)
    bread=(lag==1).sum(0)/(lag>=0).sum(0)
    b=bread[0]
    sign=2*lag[:,0]-1
    t=day.feature011.to_numpy(float)
    r=day.feature013.to_numpy(float)
    coverage=(day[["ind_deg","ana_deg","sh_deg"]]>0).all(axis=1).to_numpy()
    event=(sign>=-1)&(sign*r>=1)&(t>np.median(t))&coverage
    s=sign[event]
    n=max(1,len(s))
    resp=day.loc[event,["ind_nbr_up0","ana_nbr_up0","sh_nbr_up0"]].to_numpy(float)
    assert np.isfinite(resp).all() and np.all((resp>=0)&(resp<=1.00001))
    ind,ana,sh=np.maximum(0,s[:,None]*(resp-b)).T
    social=(ana+sh)*.5
    def gap(z):
        return (s*np.maximum(ind-z,0)).sum(-1)/n
    result=dict(date_enc=int(day.date_enc.iloc[0]),B=b,dist=abs(b-.5),week=bread.mean(),
           count=len(s),balance=s.sum()/n,coverage=event.mean(),industry=s@ind/n,
           gap=gap(social),ana_gap=gap(ana),sh_gap=gap(sh))
    size=np.floor(3*(rankdata(day.feature012)-.5)/len(day)).astype(int)[event]
    degree=(rankdata(day.ana_deg)+rankdata(day.sh_deg)-1)/(2*len(day))
    gr=(s>0)*6+size*2+(degree[event]>=.5)
    rng=np.random.default_rng([SEED,result["date_enc"]])
    shuffle=np.tile(np.arange(len(s)),(REPS,1))
    expected=0.
    for z in np.unique(gr):
        ids=np.flatnonzero(gr==z)
        expected+=s[ids]@np.maximum(ind[ids,None]-social[ids][None,:],0).mean(1)/n
        shuffle[:,ids]=rng.permuted(shuffle[:,ids],axis=1)
    result["changed"]=np.mean(shuffle!=np.arange(len(s))) if len(s) else 0
    result["expected"]=expected
    result["yesterday"]=bread[1]
    return result,gap(social[shuffle])


def load():
    keys=["date_enc","Stk_enc"]
    raw=pd.read_parquet("Train.parquet",columns=keys+LAGS+["label","feature011","feature012","feature013"])
    assert raw.label.isin([0,1]).all()
    target=raw.groupby("date_enc").label.agg(["mean","size","sum"])
    cols=keys+[k+suffix for k in ("ind","ana","sh") for suffix in ("_deg","_nbr_up0")]
    net=pd.read_parquet("Features/network_features.parquet",columns=cols,filters=[("date_enc","<",250)])
    x=raw.drop(columns="label").merge(net,on=keys,how="left",validate="1:1").sort_values(keys)
    assert len(x)==len(raw) and not x.isna().any().any()
    rows,shuffled=zip(*(snapshot(g) for _,g in x.groupby("date_enc")))
    frame=pd.DataFrame(rows).set_index("date_enc")
    np.testing.assert_array_equal(frame.index,np.arange(250))
    frame.to_csv(OUT/"features.csv")
    null=pd.DataFrame(shuffled,index=frame.index,columns=[f"null{i}" for i in range(REPS)])
    null.to_csv(OUT/"shuffled.csv")
    return pd.concat([frame,null],axis=1),target


def fit(feat,target,q,n):
    def ridge(names):
        x=feat[names].to_numpy()
        h=x[:n]
        z=((x-h.mean(0))/h.std(0).clip(1e-9)).clip(-4,4)
        a=z[:n]
        y=target["mean"].to_numpy()[:n]
        c=np.linalg.solve(a.T@a+len(a)*np.eye(a.shape[1]),a.T@(y-y.mean()))
        return y.mean()+z[q]@c
    assert n<=min(q)-1
    f={k:feat[k].to_numpy()[q] for k in ["gap","ana_gap","sh_gap","balance","industry","B"]}
    f.update(base=ridge(BASE),strong=ridge(STRONG),plus=ridge(STRONG+["gap"]))
    for j in range(REPS):
        k=f"null{j}"
        f[k]=feat[k].to_numpy()[q]
        f[f"nullplus{j}"]=ridge(STRONG+[k])
    return f


def bootstrap(s,p,n,sim):
    diff=np.subtract.outer(s,s)
    w=np.outer(p,n-p)
    wins=(.5*np.sign(diff)+.5)*w
    return ((sim@wins)*sim).sum(1)/((sim@w)*sim).sum(1)


def run():
    x,target=load()
    rows,days,draws=[],[],[]
    for tag in MAIN+SHIFTS+["frozen"]:
        origin=int(tag) if tag!="frozen" else 100
        q=np.arange(origin,origin+50) if tag!="frozen" else np.arange(150,250)
        train_n=origin-1
        pred=fit(x,target,q,train_n)
        p,n=target.loc[q,"sum"].to_numpy(),target.loc[q,"size"].to_numpy()
        table=pd.DataFrame({k:v for k,v in pred.items() if not k.startswith("null")},index=q)
        table["date_enc"]=q
        table["period"]=tag
        table["fit_end"]=origin-2
        table["actual"]=p/n
        days.append(table)
        for name,score in pred.items():
            m=metrics(score,p,n)
            if not name.startswith("null"):
                ref=roc_auc_score(np.tile([1,0],len(n)),np.repeat(score,2),sample_weight=np.column_stack([p,n-p]).ravel())
                np.testing.assert_allclose(m["auc"],ref,atol=1e-12,rtol=0)
            rows.append(dict(period=tag,name=name,**m))
        if tag in MAIN:
            starts=np.random.default_rng(SEED+origin).integers(0,50,(2000,10))
            ix=((starts[:,:,None]+np.arange(5))%50).reshape(2000,50)
            sim=np.zeros((len(ix),50))
            np.add.at(sim,(np.arange(len(ix))[:,None],ix),1)
            vals={k:bootstrap(pred[k],p,n,sim) for k in ["gap","strong","plus","base","industry"]}
            draws.append(dict(gap=vals["gap"],plus_strong=vals["plus"]-vals["strong"],
                              strong_base=vals["strong"]-vals["base"],gap_industry=vals["gap"]-vals["industry"]))
    t=pd.DataFrame(rows)
    t.to_csv(OUT/"folds.csv",index=False)
    pd.concat(days).to_csv(OUT/"daily.csv",index=False)
    main=t[t.period.isin(MAIN)]
    s=main.pivot(index="name",columns="period",values="auc").join(main.groupby("name").mean(numeric_only=True))
    s["shift"]=t[t.period.isin(SHIFTS)].groupby("name").auc.mean()
    s["frozen"]=t[t.period=="frozen"].set_index("name").auc
    s.to_csv(OUT/"summary.csv")
    print(s[~s.index.str.startswith("null")].round(6).to_string())
    rngs=[]
    for k in draws[0]:
        boot=np.mean([d[k] for d in draws],axis=0)
        lo,hi=np.quantile(boot,[.025,.975])
        rngs.append(dict(measure=k,low=lo,high=hi))
    print(rngs)
    pd.DataFrame(rngs).to_csv(OUT/"intervals.csv",index=False)
    nulls=[]
    for name,prefix in [("gap","null"),("plus","nullplus")]:
        a=s.loc[[prefix+str(j) for j in range(REPS)],"auc"]
        nulls.append(dict(name=name,observed=s.loc[name,"auc"],mean=a.mean(),sd=a.std(),beats=(s.loc[name,"auc"]>a).sum()))
    print(nulls)
    print(x.loc[100:,["count","coverage","changed"]].mean())
    pd.DataFrame(nulls).to_csv(OUT/"nulls.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
