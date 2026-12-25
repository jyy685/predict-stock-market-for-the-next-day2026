"""Descriptive combination after inspecting the three validation events. No fit."""
from pathlib import Path
import pandas as pd
D=Path('Results/V235')
a=pd.read_csv(D/'alerts.csv')
x=a.pivot(index=['pct','start','day','event'],columns='name',values='warning').reset_index()
x['either']=(x.market+x.worst_change>0).astype(int)
x[['pct','start','day','event','market','worst_change','either']].to_csv(D/'union_days.csv',index=False)
out=[]
for pct in [20,25,30]:
    for start in [0,100,150,200,250]:
        t=x[(x.pct==pct)&((x.start==start) if start else (x.start<250))]
        f=t.either==1
        out.append(dict(pct=pct,start=start,n=len(t),events=t.event.sum(),hits=t.event[f].sum(),false=(1-t.event[f]).sum(),alerts=f.sum()))
pd.DataFrame(out).to_csv(D/'union_summary.csv',index=False)
