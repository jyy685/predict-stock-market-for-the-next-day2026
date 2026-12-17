"""Two-stage forecasts from historical prefixes, no validation selection here."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtri
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from extreme_v108 import flags,evaluate,MAIN,SHIFT,auc
from single_v110 import data
OUT=Path("Results/V111")
PR=["compression","span","width","vol5","flat","turn"]
PD=["b0","gap","loc","hot_loc","hist4","asym"]
NR=[k+"_"+m for k in ("industry","analyst","shareholder") for m in ("sync","change")]
ND=[k+"_"+m for k in ("industry","analyst","shareholder") for m in ("late","central")]+["mean4"]
SETS={"price":(PR,PD),"network":(NR,ND),"joint":(PR+NR,PD+ND),"soft":(PR+NR,PD+ND)}


def ranks(ref,x):
    a=np.sort(np.asarray(ref))
    b=np.asarray(x)
    return (np.searchsorted(a,b,"left")+np.searchsorted(a,b,"right")+1)/(2*(len(a)+1))


def splits(x):
    mix=flags(x.b)==0
    for t in MAIN+SHIFT+["freeze"]:
        start,stop,end=(150,249,98) if t=="freeze" else (t,t+49,t-2)
        yield t,x.index[mix&(x.index<=end)],x.index[mix&(x.index>=start)&(x.index<=stop)]


def report(x,g,c=.2):
    a=flags(x.y.to_numpy(),c)
    e,d,s=g["risk"].to_numpy(),g["direction"].to_numpy(),g["signed"].to_numpy()
    val=evaluate(x,e,d,s,c)
    val.update(pos_auc=auc(a==1,g.bull_score),neg_auc=auc(a==-1,g.bear_score),
               raw=evaluate(x,e,d,c=c)["market"],centered=evaluate(x,e,d,g["centered"],c=c)["market"])
    return val


def forecasts(x,f,tr,te):
    assert max(tr)<min(te)-1
    z=pd.DataFrame({k:ndtri(ranks(f.loc[tr,k],f[k]).clip(.023,.977)) for k in sorted(set(PR+PD+NR+ND))},index=f.index)
    result=[]
    for name,(risk,signal) in SETS.items():
        def prob(use,cols,target):
            lr=LogisticRegression(C=4/len(use),solver="lbfgs",tol=1e-9).fit(z.loc[use,cols],target)
            return lr.predict_proba(z.loc[te,cols])[:,1]
        e=prob(tr,risk,flags(x.loc[tr,"y"])!=0)
        a=flags(x.loc[tr,"y"],.30 if name=="soft" else .2)
        subset=tr[a!=0]
        d=prob(subset,signal,a.loc[subset]>0)
        prior=(a.loc[subset]>0).mean()
        result.append(pd.DataFrame(dict(name=name,risk=e,direction=d,signed=e*(2*d-1),centered=e*(d-prior),
                           bull_score=e*d,bear_score=e*(1-d),train_n=len(tr),dir_n=len(subset)),index=te))
    return pd.concat(result)


def summarize(frame,x):
    rows=[]
    for period,u in list(frame.groupby("period",sort=False))+[("main",frame[frame.period.isin(MAIN)]),("shift",frame[frame.period.isin(SHIFT)])]:
        for name,g in u.groupby("name"):
            assert not g.index.duplicated().any()
            rows.append(dict(period=period,name=name,**report(x.loc[g.index],g)))
    s=pd.DataFrame(rows)
    avg=s[s.period.isin(MAIN)].groupby("name",as_index=False).mean(numeric_only=True).assign(period="avg")
    return pd.concat([s,avg],ignore_index=True)


def run():
    x,f=data()
    scores=pd.concat([forecasts(x,f,tr,te).assign(period=t) for t,tr,te in splits(x)])
    scores.to_csv(OUT/"daily.csv")
    s=summarize(scores,x)
    s.to_csv(OUT/"summary.csv",index=False)
    print(s[(s.period.isin(["avg","main"]))|(s.name=="joint")].round(4).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
