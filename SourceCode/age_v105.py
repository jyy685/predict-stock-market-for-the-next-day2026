"""Compare analyst graph vintages on the same observable support. Train only."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from event_v96 import read,N,HIST,panel,valid
from lags_v103 import evaluate
from response_v98 import scoring,interval
from review_v24 import PRIMARY,SHIFTS,TRAIN
OUT=Path("Results/V105")


def base(g):
    lim=["up_lag"+str(k) for k in range(5)]
    h=g[valid(g)&(g[lim]>=0).all(axis=1)]
    ids=h.Stk_enc.to_numpy()
    a=np.zeros((N,5),np.int8)
    a[ids]=h[lim].to_numpy(np.int8)
    tr=np.zeros(N)
    tr[ids]=h.feature011
    ok=np.zeros(N,bool)
    ok[ids]=True
    return ok,a,tr


def run():
    ind=np.load(HIST/"industry.npy")
    prices={t:base(g) for t,g in panel().groupby("date_enc") if t>=75}
    oldest=read(48)
    shared=np.zeros(N,bool)
    shared[oldest["nodes"]]=True
    rows,diag=[],[]
    for tag in PRIMARY+SHIFTS+["frozen"]:
        origin,start,end=TRAIN[tag]
        prev=read(origin-2)
        universe=np.zeros(N,bool)
        universe[prev["nodes"]]=True
        for t in range(start,end+1):
            today=read(t)
            ok,lag,tr=prices[t]
            keep=ok&universe&shared
            def keys(snap):
                k=snap["k"]
                i,j=k//N,k%N
                return k[keep[i]&keep[j]&(ind[t,i]==ind[t,j])]
            curr,old,k48=map(keys,[today,prev,oldest])
            keep_edges=np.intersect1d(curr,old,assume_unique=True)
            add=np.setdiff1d(curr,old,assume_unique=True)
            lost=np.setdiff1d(old,curr,assume_unique=True)
            assert len(curr)==len(keep_edges)+len(add) and len(old)==len(keep_edges)+len(lost)
            scores={}
            for name,k in dict(today=curr,old=old,oldest=k48,persistent=keep_edges,add=add,lost=lost).items():
                i,j=k//N,k%N
                group=np.unique(ind[t,i],return_inverse=True)[1]
                scores[name]=evaluate(lag,tr,i,j,group,int(group.max()+1) if len(k) else 0,np.arange(N)[None,:]).mean()
                diag.append(dict(period=tag,date_enc=t,name=name,edges=len(k),firms=keep.sum()))
            rows.append(dict(period=tag,date_enc=t,**scores,change=scores["today"]-scores["old"]))
    f=pd.DataFrame(rows)
    pd.DataFrame(diag).to_csv(OUT/"support.csv",index=False)
    s=scoring(f,OUT)
    out=[]
    for k in ["old","oldest","persistent"]:
        lo,hi=interval(f,"today",k)
        out.append(dict(versus=k,diff=s.at["today","auc"]-s.at[k,"auc"],low=lo,high=hi))
    pd.DataFrame(out).to_csv(OUT/"paired.csv",index=False)
    print(s.round(6).to_string(),out)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
