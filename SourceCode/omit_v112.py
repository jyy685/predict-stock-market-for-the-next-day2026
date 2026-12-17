"""Omit in turn each sector represented at the start of Train evaluation."""
import numpy as np
import pandas as pd
from event_v96 import panel,valid,HIST
from extreme_v108 import labels,flags,auc
from rotation_v112 import OUT


def run():
    ind=np.load(HIST/"industry.npy")
    x=labels()
    days=x.index[(x.index>=100)&(flags(x.b)==0)]
    keep=["up_lag"+str(i) for i in range(5)]
    rows=[]
    for t,g in panel().groupby("date_enc"):
        if t not in days:
            continue
        h=g[valid(g)&(g[keep]>=0).all(axis=1)]
        ids=h.Stk_enc.to_numpy()
        if t==100:
            initial=ind[t,ids]
            groups=[ids[initial==v] for v in np.unique(initial) if (initial==v).sum()>=2]
        s=ind[t,ids]
        a=h.up_lag0.to_numpy(float)-h.up_lag1.to_numpy(float)
        n=np.bincount(s)
        q=np.bincount(s,a)
        weights=n-1
        for j,members in enumerate(groups):
            common=np.intersect1d(ids,members,assume_unique=True)
            if not len(common):
                continue
            target=np.bincount(ind[t,common]).argmax()
            val=(weights@q-weights[target]*q[target])/(weights@n-weights[target]*n[target])-(a.sum()-q[target])/(len(a)-n[target])
            rows.append(dict(date_enc=t,group=j,value=val,removed=n[target],initial=len(members)))
    r=pd.DataFrame(rows)
    result=[]
    for j,h in r.groupby("group"):
        result.append(dict(group=j,n=len(h),initial=h.initial.iloc[0],average_removed=h.removed.mean(),
            event=auc(flags(x.loc[h.date_enc,"y"].to_numpy())!=0,h.value)))
    s=pd.DataFrame(result)
    s.to_csv(OUT/"leave_sector.csv",index=False)
    print(s[s.n==len(days)].event.describe(),len(s))


if __name__=="__main__":
    run()
