"""Snapshot-only microstructure persistence and unsigned activity."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from quiet_v80 import panel,orient
from review_v24 import TRAIN,PRIMARY,SHIFTS
from retrieval_v65 import metrics
OUT=Path("Results/V81")
ODD=["open_balance","open_gap","close_balance","close_up","span_balance"]


def data(split):
    f,_,y=panel(split)
    key=["sample_id","date_enc","Stk_enc"]
    l=pd.read_parquet(split+".parquet",columns=key+["up_lag1"])
    v=pd.read_parquet(f"outputs/v14/{split}_features.parquet",columns=key+["v_gap","v_intra","v_missing"])
    df=v.merge(l,on=key,validate="1:1")
    assert len(df)==len(l)==len(v)
    records=[]
    for day,g in df.groupby("date_enc"):
        h=g[(g.up_lag1>=0)&(g.v_missing==0)]
        a=h.up_lag1.to_numpy(float)*2-1
        b,c=[np.sign(np.where(abs(x)>1.5e-5,x,0)) for x in [h.v_gap,h.v_intra]]
        r=np.corrcoef([a,b,c])
        records.append(dict(date_enc=day,M=(a+b+c).mean()/3,overnight=r[0,1],within=r[1,2]))
    d=pd.DataFrame(records).set_index("date_enc")
    d["C"]=(d.overnight+d.within)/2
    np.testing.assert_array_equal(f.index,d.index)
    assert np.isfinite(d.to_numpy()).all()
    return f.drop(columns=ODD),d,y


def rank(h,q):
    r=np.sort(h)
    return (np.searchsorted(r,q,"left")+np.searchsorted(r,q,"right"))/(2*len(h))-.5


def run():
    f,d,y=data("Train")
    rows,days=[],[]
    def evaluate(tag,origin,a,b):
        end=origin-2
        assert end<=248 and end<=a-2
        h=f.loc[:end]
        signs=orient(h,y.loc[:end])
        act=np.mean([signs[k]*rank(h[k],f[k]) for k in h],axis=0).round(10)
        raw=d.M*np.tanh(d.C/.1)
        av=rank(act[:end+1],act[a:b+1])
        dr=rank(raw.loc[:end],raw.loc[a:b])
        q=d.loc[a:b]
        t=y.loc[a:b]
        s=pd.DataFrame(dict(activity=av,micro=dr,joint=(av+dr)/2,M=q.M,reverse=-q.M,
                       night=q.M*np.tanh(q.overnight/.1),intra=q.M*np.tanh(q.within/.1),C=q.C))
        days.append(s.assign(period=tag,fit_end=end))
        if b<=249:
            for lag in range(5,len(q),5):
                offset=q.M*np.tanh(np.roll(q.C,lag)/.1)
                s["placebo"+str(lag)]=(av+rank(raw.loc[:end],offset))/2
        for k in s:
            vals=metrics(s[k].to_numpy().round(10),t["sum"].to_numpy(),t["size"].to_numpy())
            rows.append(dict(period=tag,name=k,**vals))
    for tag in PRIMARY+SHIFTS+["frozen"]:
        evaluate(tag,*TRAIN[tag])
    r=pd.DataFrame(rows)
    main=r[r.period.isin(PRIMARY)]
    s=main.pivot(index="name",columns="period",values="auc").join(main.groupby("name").mean(numeric_only=True))
    s["shift"]=r[r.period.isin(SHIFTS)].groupby("name").auc.mean()
    s["frozen"]=r[r.period=="frozen"].set_index("name").auc
    print(s.round(6).to_string())
    s.to_csv(OUT/"summary.csv")
    j=s.loc["joint"]
    if min(j[PRIMARY+["far","shift","frozen"]])>.5 and j.auc>=.55:
        vf,vd,vy=data("Validation")
        f,d,y=[pd.concat([u,v]) for u,v in [(f,vf),(d,vd),(y,vy)]]
        evaluate("validation",250,250,274)
        print(pd.DataFrame(rows).tail(8).round(6).to_string(index=False))
    pd.DataFrame(rows).to_csv(OUT/"folds.csv",index=False)
    pd.concat(days).to_csv(OUT/"daily.csv")
    d.to_csv(OUT/"states.csv")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
