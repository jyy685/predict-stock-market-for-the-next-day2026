"""One date, one event. Event-conditioned and deployable metrics are separate."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

OUT=Path("Results/V108")
MAIN=[100,150,200]
SHIFT=[75,125,175]


def labels(split="Train"):
    if split not in ["Train","Validation"]:
        raise ValueError(split)
    k=[f"up_lag{i}" for i in range(5)]
    g=pd.read_parquet(split+".parquet",columns=["date_enc","label"]+k)
    x=g.groupby("date_enc").label.agg(["sum","size","mean"]).rename(columns={"sum":"p","size":"n","mean":"y"})
    b=g[k].where(g[k]>=0).groupby(g.date_enc).mean()
    x["b"]=b[k[0]]
    x["prev"]=b[k[1]]
    x["hist"]=b[k[1:]].mean(axis=1)
    x["vol5"]=b.std(axis=1)
    x["ext5"]=(b-.5).abs().mean(axis=1)
    return x


def flags(y,c=.2):
    return (y>1-c).astype(int)-(y<c).astype(int)


def auc(y,s):
    y=np.asarray(y,dtype=float)
    s=np.asarray(s)
    a=y.sum()
    if not 0<a<len(y):
        return np.nan
    return (rankdata(s)@y-a*(a+1)/2)/(a*(len(y)-a))


def pair_auc(x,s):
    p=x.p.to_numpy()
    n=x.n.to_numpy()
    w=np.outer(p,n-p)
    return .5+.5*(w*np.sign(np.subtract.outer(s,s))).sum()/w.sum()


def evaluate(x,e,d,score=None,c=.2):
    e,d=np.asarray(e),np.asarray(d)
    s=d if score is None else np.asarray(score)
    a=flags(x.y.to_numpy(),c)
    m=a!=0
    assert np.isfinite(e+d+s).all()
    return dict(days=len(x),bull=(a==1).sum(),bear=(a==-1).sum(),
        event=auc(m,e),ap=average_precision_score(m,e) if m.any() else np.nan,
        direction=auc(a[m]>0,d[m]),up=auc(a==1,s),down=auc(a==-1,-s),
        market=pair_auc(x,s))


def masks(x):
    return dict(all=np.ones(len(x),bool),mixed=(flags(x.b.to_numpy())==0),core=x.b.between(.35,.65).to_numpy(),
                already=flags(x.b.to_numpy())!=0)


def run():
    x=labels()
    x["today"]=flags(x.b)
    x["next"]=flags(x.y)
    x.to_csv(OUT/"dates.csv")
    rows=[]
    for t in [0,50,100,150,200,"main","full"]:
        u=x.loc[t:t+49] if isinstance(t,int) else (x.loc[100:] if t=="main" else x)
        for group,mask in masks(u).items():
            f=u.loc[mask]
            rows.append(dict(period=t,group=group,n=len(f),up=(f.next==1).sum(),down=(f.next==-1).sum(),
                             rate=(f.next!=0).mean(),up_share=(f.loc[f.next!=0,"next"]>0).mean()))
    z=pd.DataFrame(rows)
    print(z.to_string(index=False))
    z.to_csv(OUT/"cohorts.csv",index=False)
    pd.crosstab(x.today,x.next).to_csv(OUT/"transitions.csv")
    rows=[]
    for group,mask in masks(x.loc[100:]).items():
        u=x.loc[100:].loc[mask]
        for name,e,d in [("today",abs(u.b-.5),u.b),("reverse",abs(u.b-.5),-u.b),
                ("previous",abs(flags(u.prev)),u.prev),("history",u.ext5,u["hist"]),
                ("volatility",u.vol5,u.b-u["hist"]),("constant",-u.b*0,u.b*0-1)]:
            rows.append(dict(group=group,name=name,**evaluate(u,e,d)))
    r=pd.DataFrame(rows)
    print(r[r.group.isin(["all","mixed"])].round(5).to_string(index=False))
    r.to_csv(OUT/"baseline.csv",index=False)


if __name__=="__main__":
    run()
