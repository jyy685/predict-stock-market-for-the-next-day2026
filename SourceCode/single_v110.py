"""Standalone simple signals on days starting with market disagreement."""
import numpy as np
import pandas as pd
from pathlib import Path
from extreme_v108 import labels,masks,flags,evaluate,MAIN,auc

OUT=Path("Results/V110")
KEYS={"compression":1,"industry_sync":-1,"analyst_sync":-1,"shareholder_sync":-1,"analyst_change":-1,
      "industry_change":-1,"shareholder_change":-1,"hot_loc":1,"analyst_late":1,"mean4":1,
      "b0":1,"vol5":-1,"span":1,"width":-1}


def data():
    x=labels()
    f=pd.read_csv("Results/V109/features.csv",index_col=0)
    assert f.index.equals(x.index)
    return x,f


def run():
    x,f=data()
    results=[]
    for tag in ["main",*MAIN,"early"]:
        u=x.loc[100:] if tag=="main" else (x.loc[:98] if tag=="early" else x.loc[tag:tag+49])
        for name,mask in masks(u).items():
            if name=="already" or (tag!="main" and name=="core"):
                continue
            v=u.loc[mask]
            for k,sign in KEYS.items():
                s=f.loc[v.index,k].to_numpy()*sign
                results.append(dict(period=tag,group=name,name=k,sign=sign,**evaluate(v,s,s)))
    r=pd.DataFrame(results)
    r.to_csv(OUT/"fixed.csv",index=False)
    print(r[(r.period=="main")&(r.group=="mixed")].round(4).to_string(index=False))
    rows=[]
    for key in f:
        for subset in ["mixed","all"]:
            row=dict(name=key,group=subset)
            for tag in ["main",*MAIN,"early"]:
                u=x.loc[100:] if tag=="main" else (x.loc[:98] if tag=="early" else x.loc[tag:tag+49])
                q=u.loc[masks(u)[subset]]
                a=flags(q.y.to_numpy())
                z=f.loc[q.index,key].to_numpy()
                row["risk_"+str(tag)]=auc(a!=0,z)
                row["dir_"+str(tag)]=auc(a[a!=0]>0,z[a!=0])
                row["bull_"+str(tag)]=auc(a==1,z)
                row["bear_"+str(tag)]=auc(a==-1,z)
            rows.append(row)
    q=pd.DataFrame(rows)
    q.to_csv(OUT/"explore.csv",index=False)
    for k in ["risk","dir","bull","bear"]:
        a=q.query("group=='mixed'").set_index("name").filter(regex="^"+k+"_")
        print(a.loc[(a[k+"_main"]-.5).abs().nlargest(7).index].round(4).to_string())


if __name__=="__main__":
    run()
