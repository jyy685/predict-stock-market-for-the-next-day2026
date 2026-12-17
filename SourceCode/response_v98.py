"""Propagation from central companies to the market. Daily graph differences for diagnosis only."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from event_v96 import HIST, read, roles, changes, common, panel, valid, N
from review_v24 import PRIMARY, SHIFTS, TRAIN
from retrieval_v65 import metrics
from industry_v84 import bootstrap
OUT=Path("Results/V98")


def make(g):
    assert "label" not in g and g.date_enc.nunique()==1
    h=g[valid(g)&(g.up_lag1>=0)]
    i=h.Stk_enc.to_numpy()
    obs=np.zeros(N,bool)
    obs[i]=True
    r,o,w,t,b,u,lag=h[["v_ret","v_gap","v_range","feature011","v_bounce","up_lag0","up_lag1"]].to_numpy(float).T
    past=h[["up_lag"+str(j) for j in range(1,5)]].to_numpy(float)
    hist=np.maximum(past,0).sum(1)/(past>=0).sum(1)
    vals=dict(delay=lag-u,lag=lag,up=u,history=hist-u,gap=o,fade=o-r,ret=r,
              location=b/np.maximum(w,1e-5),turn=rankdata(t)/len(t),span=rankdata(w)/len(t),
              agree=(lag==u),jump=rankdata(abs(o))/len(t),recover=(u>lag),lost=(u<lag),
              turn_dir=(rankdata(t)/len(t)-.5)*(u-.5))
    m=np.full((N,len(vals)),np.nan)
    m[i]=np.column_stack(list(vals.values()))
    return m,obs,list(vals)


def contrasts(ids,m,obs,keys):
    a,b=[ids[k][obs[ids[k]]] for k in ["hub","leaf"]]
    if not min(len(a),len(b)):
        return dict.fromkeys(keys,0.)
    return dict(zip(keys,m[a].mean(0)-m[b].mean(0)))


def scoring(frame,out,extra=()):
    target=pd.read_parquet("Train.parquet",columns=["date_enc","label"]).groupby("date_enc").label.agg(["sum","size"])
    rows=[]
    for tag,u in frame.groupby("period",sort=False):
        x=u.drop(columns="period").set_index("date_enc")
        p,n=target.loc[x.index].to_numpy().T
        assert np.isfinite(x.to_numpy()).all()
        for name in x:
            rows.append(dict(period=tag,name=name,**metrics(x[name].to_numpy(),p,n)))
    r=pd.DataFrame(rows)
    r.to_csv(out/"folds.csv",index=False)
    a=r[r.period.isin(PRIMARY)]
    s=a.pivot(index="name",columns="period",values="auc").join(a.groupby("name").mean(numeric_only=True))
    s["shift"]=r[r.period.isin(SHIFTS)].groupby("name").auc.mean()
    for label in ["frozen",*extra]:
        s[label]=r[r.period==label].set_index("name").auc
    s.to_csv(out/"summary.csv")
    frame.to_csv(out/"daily.csv",index=False)
    return s


def interval(frame,name,other=None):
    target=pd.read_parquet("Train.parquet",columns=["date_enc","label"]).groupby("date_enc").label.agg(["sum","size"])
    b=[]
    for tag in PRIMARY:
        x=frame[frame.period==tag].set_index("date_enc")
        p,n=target.loc[x.index].to_numpy().T
        def one(k):
            return .5+bootstrap(x[k].to_numpy(),p,n,np.random.default_rng(981216+int(tag)))
        b.append(one(name)-(one(other) if other else 0))
    return np.quantile(np.mean(b,axis=0),[.025,.975])


def run():
    inputs={t:make(g) for t,g in panel().groupby("date_enc") if t>=75}
    with np.load(HIST/"roles.npz") as z:
        daily=dict(z)
    rows,overlap=[],[]
    for tag in PRIMARY+SHIFTS+["frozen"]:
        start,a,b=TRAIN[tag]
        old=read(start-2)
        prior=np.zeros(N*N,np.uint8)
        prior[old["k"]]=old["w"]
        now=np.zeros_like(prior)
        for t in range(a,b+1):
            m,obs,keys=inputs[t]
            curr=read(t)
            now[curr["k"]]=curr["w"]
            plus,minus=changes(old,curr,prior,now,common(old,curr))
            now[curr["k"]]=0
            result={}
            for name,edges in [("add",plus),("loss",minus)]:
                ids,_=roles(edges)
                actual={k:np.flatnonzero(daily[name+"_"+k][t]) for k in ["hub","leaf"]}
                for kind,group in [("fixed",ids),("adjacent",actual)]:
                    score=contrasts(group,m,obs,keys)
                    result.update({f"{kind}_{name}_{k}":v for k,v in score.items()})
                both=len(np.intersect1d(ids["hub"],actual["hub"]))
                overlap.append(dict(period=tag,date_enc=t,event=name,age=t-start+2,fixed=len(ids["hub"]),
                    daily=len(actual["hub"]),both=both,precision=both/max(1,len(ids["hub"])),recall=both/len(actual["hub"])))
            rows.append(dict(period=tag,date_enc=t,**result))
    frame=pd.DataFrame(rows)
    pd.DataFrame(overlap).to_csv(OUT/"overlap.csv",index=False)
    s=scoring(frame,OUT)
    name="fixed_add_delay"
    low,high=interval(frame,name)
    pd.DataFrame([dict(name=name,low=low,high=high)]).to_csv(OUT/"ci.csv",index=False)
    print(s.loc[s.index.str.contains("_add_")].round(5).to_string(),low,high)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
