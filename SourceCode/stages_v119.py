"""Auxiliary future labels are used only in training folds; no adjacent-day predictors."""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from extreme_v108 import flags,evaluate,MAIN,SHIFT
from gate_v111 import data,splits,ranks
OUT=Path("Results/V119")
PRICE=["b0","hist4","body","loc","hot_loc","gap_up","flat","opposite"]
NET=["industry_lag","industry_sync","analyst_late","shareholder_change","mean4"]


def estimate(f,target,tr,te,cols):
    assert max(tr)+1<min(te)
    # Only labels ending before this forecast block are available to this fit.
    hist=target.loc[tr].to_numpy()
    z=np.column_stack([ranks(f.loc[tr,k],f.loc[tr.union(te),k]) for k in cols])
    a=z[:len(tr)]
    z=(z-a.mean(0))/np.maximum(a.std(0),.01)
    a,b=z[:len(tr)],z[len(tr):]
    truth=(hist-hist.mean(0))/hist.std(0)
    coef=np.linalg.solve(a.T@a+np.eye(len(cols))*len(tr),a.T@truth)
    q=b@coef
    return pd.DataFrame(dict(opening=q[:,0],body=q[:,1],direct=q[:,2],combined=q[:,:2].mean(1)),index=te)


def run():
    x,f=data()
    y=pd.read_csv("Results/V118/retrospective.csv",index_col=0)[["open_half","body_half"]].reindex(x.index)
    y["y"]=x.y
    rows=[]
    for t,tr,te in splits(x):
        for name,cols in [("price",PRICE),("network",NET),("both",PRICE+NET)]:
            rows.append(estimate(f,y,tr,te,cols).assign(period=t,features=name))
    d=pd.concat(rows)
    d.to_csv(OUT/"daily.csv")
    stats=[]
    for tag,u in list(d.groupby("period",sort=False))+[("main",d[d.period.isin(MAIN)]),("shift",d[d.period.isin(SHIFT)])]:
        for name,g in u.groupby("features"):
            for col,target in [("opening","open_half"),("body","body_half"),("combined","y"),("direct","y")]:
                a=g[col]
                metrics=evaluate(x.loc[g.index],abs(a),a)
                rho=spearmanr(a,y.loc[g.index,target],nan_policy="omit").statistic
                stats.append(dict(period=tag,features=name,score=col,rho=rho,**metrics))
    r=pd.DataFrame(stats)
    r.to_csv(OUT/"summary.csv",index=False)
    print(r[(r.period=="main")|((r.features=="both")&(r.score=="combined"))].round(5).to_string(index=False))


if __name__=="__main__":
    run()
