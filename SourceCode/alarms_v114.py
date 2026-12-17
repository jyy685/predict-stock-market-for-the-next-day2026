"""Executable advance alarms vs performance conditional on a realised extreme."""
from pathlib import Path
import numpy as np
import pandas as pd
from extreme_v108 import MAIN, SHIFT, flags, evaluate, pair_auc, auc
from gate_v111 import data,ranks,splits
OUT=Path("Results/V114")
MODELS={
    "joint":(["industry_lag","-hist4","-industry_sync"],["mean4","gap_width","ret_abs"]),
    "two":(["industry_lag"],["mean4"]),
    "price":(["-hist4","-vol5","compression"],["gap_width","ret_abs"]),
    "reverse":(["industry_lag"],["-b0"])}


def predict(f,tr,te,name):
    assert max(tr)<min(te)-1 and "y" not in f
    risk,direction=MODELS[name]
    def avg(cols):
        z=[]
        for k in cols:
            val=f[k.lstrip("-")]
            r=ranks(val.loc[tr],val)
            z.append(1-r if k.startswith("-") else r)
        return pd.Series(np.mean(z,axis=0),index=f.index)
    r=avg(risk)
    d=avg(direction)
    risk_cut=r.loc[tr].quantile(.75)
    dir_cut=d.loc[tr].median()
    z=pd.DataFrame(dict(name=name,risk=r,direction=d,score=r*(2*d-1),above=r*d,below=r*(1-d),
                        alert=r>=risk_cut,bull=d>=dir_cut,risk_cut=risk_cut,dir_cut=dir_cut),index=f.index)
    return z.loc[te]


def measure(g,x,threshold=.2):
    y=flags(x.y.to_numpy(),threshold)
    assert g.index.equals(x.index)
    a=g.alert.to_numpy()
    high=g.bull.to_numpy()
    event=y!=0
    pos=y>0
    neg=y<0
    joint=(a&event&(pos==high))
    hit=(event&a)
    prob=evaluate(x,g.risk,g.direction,g.score,threshold)
    return dict(**prob,bull_auc=auc(pos,g.above),bear_auc=auc(neg,g.below),
        alerts=a.sum(),caught=hit.sum(),wrong_alarm=(a&~event).sum(),bull_ok=(joint&pos).sum(),bear_ok=(joint&neg).sum(),
        joint=joint.sum(),always_down=(a&neg).sum(),wrong_way=(hit&~joint).sum(),
        all_dir_ok=(event&(pos==high)).sum(),all_up_hit=(pos&high).sum(),all_down_hit=(neg&~high).sum(),
        alert_only=pair_auc(x,np.where(a,np.where(high,1.,-1.),0.)))


def run():
    x,f=data()
    rows=[]
    for t,tr,te in splits(x):
        for name in MODELS:
            rows.append(predict(f,tr,te,name).assign(period=t))
    frame=pd.concat(rows)
    frame.to_csv(OUT/"daily.csv")
    stats=[]
    for t,u in list(frame.groupby("period",sort=False))+[("main",frame[frame.period.isin(MAIN)]),("shift",frame[frame.period.isin(SHIFT)])]:
        for k,g in u.groupby("name"):
            assert g.index.is_unique
            stats.append(dict(period=t,name=k,**measure(g,x.loc[g.index])))
    s=pd.DataFrame(stats)
    s.to_csv(OUT/"summary.csv",index=False)
    print(s[(s.period=="main")|(s.name=="joint")].round(4).to_string(index=False))
    full=[]
    for k,g in frame[frame.period.isin(MAIN)].groupby("name"):
        u=x.loc[100:]
        scores=g.score.reindex(u.index,fill_value=0).to_numpy()
        full.append(dict(name=k,full_auc=pair_auc(u,scores)))
    print(full)
    pd.DataFrame(full).to_csv(OUT/"whole.csv",index=False)


if __name__=="__main__":
    run()
