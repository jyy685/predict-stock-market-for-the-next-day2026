"""Where did the frozen AUC come from? Exact pair contributions and covariate positions."""
import numpy as np
import pandas as pd
from pathlib import Path
from extreme_v108 import labels,MAIN,flags,pair_auc
from gate_v111 import ranks
from alarms_v114 import MODELS
OUT=Path("Results/V117")


def audit(split):
    istrain=split=="Train"
    x=labels(split)
    if istrain:
        x=x.loc[100:]
        frame=pd.read_csv("Results/V114/daily.csv",index_col=0)
        g=frame[(frame.name=="joint")&frame.period.isin([str(t) for t in MAIN])]
    else:
        g=pd.read_csv("Results/V115/locked.csv",index_col=0).query("name=='joint'")
    ok=x.index.isin(g.index)
    assert np.array_equal(ok,flags(x.b)==0)
    s=g.score.reindex(x.index,fill_value=0).to_numpy()
    p,n=x[["p","n"]].to_numpy(float).T
    i,j=np.triu_indices(len(x),1)
    weight=p[i]*n[j]-p[j]*n[i]
    gain=weight*np.sign(s[i]-s[j])/(2*p.sum()*(n-p).sum())
    assert abs(gain.sum()+.5-pair_auc(x,s))<1e-12
    pairs=[]
    for name,z in [("eligible",ok),("real_extreme",flags(x.y.to_numpy())!=0)]:
        count=z[i].astype(int)+z[j].astype(int)
        for k in [0,1,2]:
            v=gain[count==k]
            pairs.append(dict(split=split,type=name,count=k,n=len(v),correct=(v>0).sum(),
                              wrong=(v<0).sum(),contribution=v.sum(),possible=abs(weight[count==k]).sum()/(2*p.sum()*(n-p).sum())))
    summary=[]
    for flag in [True,False]:
        m=ok==flag
        a=flags(x.y.to_numpy()[m])
        summary.append(dict(split=split,mixed=flag,n=m.sum(),bull=(a==1).sum(),bear=(a==-1).sum(),
            event=(a!=0).mean(),avg_y=p[m].sum()/n[m].sum(),avg_score=s[m].mean(),above=(s[m]>0).sum()))
    return pairs,summary


def run():
    pairs,groups=[],[]
    for tag in ["Train","Validation"]:
        a,b=audit(tag)
        pairs+=a
        groups+=b
    tr=labels()
    ref=tr.index[(tr.index<=248)&(flags(tr.b)==0)]
    vf=pd.read_csv("Results/V115/features.csv",index_col=0)
    held=pd.read_csv("Results/V115/locked.csv",index_col=0).query("name=='joint'")
    train=pd.read_csv("Results/V109/features.csv",index_col=0)
    summary=[]
    for role,cols in zip(["risk","direction"],MODELS["joint"]):
        arr=[]
        for name in cols:
            col=name.lstrip("-")
            q=ranks(train.loc[ref,col],vf.loc[held.index,col])
            if name.startswith("-"):
                q=1-q
            arr.append(q)
            summary.append(dict(role=role,name=name,mean=q.mean(),median=np.median(q),
                       above90=(q>.9).sum(),above50=(q>.5).sum(),below10=(q<.1).sum()))
        np.testing.assert_allclose(np.mean(arr,0),held[role],atol=1e-12,rtol=0)
    for rows,k in [(summary,"levels"),(pairs,"pairs"),(groups,"groups")]:
        f=pd.DataFrame(rows)
        f.to_csv(OUT/(k+".csv"),index=False)
        print(f.round(6).to_string(index=False))


if __name__=="__main__":
    run()
