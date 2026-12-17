"""When does the sign become visible? Retrospective Train analysis only."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from extreme_v108 import labels,flags
from event_v96 import HIST,read,degree
OUT=Path("Results/V118")
EPS=1.5e-5


def run():
    x=labels()
    ind=np.load(HIST/"industry.npy")
    keys=["date_enc","Stk_enc"]
    r=pd.read_parquet("Train.parquet",columns=keys+["label"])
    v=pd.read_parquet("outputs/v14/Train_features.parquet",columns=keys+["v_gap","v_ret","v_missing"])
    v["date_enc"]-=1
    future=r.merge(v,on=keys,validate="1:1")
    future=future[future.v_missing==0]
    assert future.date_enc.max()==248
    rows=[]
    for t,g in future.groupby("date_enc"):
        y=x.at[t,"y"]
        b=x.at[t,"b"]
        target=int(flags(np.array([y]))[0])
        o,r0,z=g[["v_gap","v_ret","label"]].to_numpy(float).T
        intr=r0-o
        gap=(o>EPS).astype(float)
        body=(intr>EPS).astype(float)
        ids=g.Stk_enc.to_numpy()
        groups=ind[t,ids]
        n=np.bincount(groups)[groups]
        wt=(1/n)*(n>=10)
        dg=degree(read(t)["k"])[ids]
        hot=dg>=np.quantile(dg,.75)
        def mid(q):
            return np.mean((q>EPS)+.5*(abs(q)<=EPS))
        event=(b>=.2)&(b<=.8)
        rows.append(dict(date_enc=t,start=b,mixed=event,y=y,target=target,n=len(z),
             fraction=len(z)/x.at[t,"n"],close=z.mean(),opening=gap.mean(),open_half=mid(o),body=body.mean(),body_half=mid(intr),
             open_ind=np.average(gap,weights=wt),close_ind=np.average(z,weights=wt),
             open_hub=gap[hot].mean(),close_hub=z[hot].mean(),switch=np.mean(gap!=z),
             flat=np.mean(abs(r0)<=EPS),open_flat=np.mean(abs(o)<=EPS),
             disagree=np.mean((r0>EPS)!=z)))
    d=pd.DataFrame(rows)
    d.to_csv(OUT/"retrospective.csv",index=False)
    results=[]
    for name,m in [("mixed",d.mixed),("main",d.mixed&(d.date_enc>=100)),("already",~d.mixed)]:
        for side in [1,-1,0]:
            h=d[m&(d.target==side)]
            if not len(h):
                continue
            row=dict(group=name,side=side,n=len(h),avg_y=h.y.mean(),switch=h.switch.mean(),
                     flat=h.flat.mean(),open_flat=h.open_flat.mean(),min_coverage=h.fraction.min())
            if side:
                for col in ["start","opening","open_half","body","body_half","close","open_ind","open_hub","close_ind","close_hub"]:
                    q=h[col] if side>0 else 1-h[col]
                    row[col]=q.mean()
                    row[col+"_majority"]=(q>.5).sum()
                    row[col+"_strong"]=(q>.8).sum()
            results.append(row)
    s=pd.DataFrame(results)
    s.to_csv(OUT/"summary.csv",index=False)
    print(s[s.side!=0].round(4).to_string(index=False))
    print(len(future),d.disagree.mean(),d.fraction.min(),abs(d.close-d.y).max())


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
