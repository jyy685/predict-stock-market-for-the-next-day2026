"""Audit temporal residuals on Train, and explain scores already locked by V104."""
from pathlib import Path
import numpy as np
import pandas as pd
from response_v98 import scoring,interval
OUT=Path("Results/V107")


def audit():
    x=pd.read_csv("Results/V106/daily.csv")
    null=x[[f"null{k}" for k in range(99)]].to_numpy()
    counts=x.counts.to_numpy()
    mean=null.mean(1)
    z=x[["date_enc","period"]].copy()
    z["minus_counts"]=x["main"]-counts
    z["minus_random"]=x["main"]-mean
    z["structure"]=mean-counts
    # Each pseudo-observation is compared with the mean of the other 99,
    # including the real observation, just as main is compared with 99 shuffles.
    pseudo=null-(null.sum(1)[:,None]-null+x["main"].to_numpy()[:,None])/99
    z=pd.concat([z,pd.DataFrame(null-counts[:,None]).add_prefix("nc"),pd.DataFrame(pseudo).add_prefix("nr")],axis=1)
    s=scoring(z,OUT)
    rows=[]
    for k,tag in [("minus_counts","nc"),("minus_random","nr")]:
        baseline=s.loc[s.index.str.startswith(tag),"auc"]
        lo,hi=interval(z,k)
        rows.append(dict(name=k,mean=s.at[k,"auc"],low=lo,high=hi,beats=(baseline<s.at[k,"auc"]).sum(),
                         random_mean=baseline.mean(),random_max=baseline.max()))
    pd.DataFrame(rows).to_csv(OUT/"checks.csv",index=False)
    print(s.loc[["minus_counts","minus_random","structure"]].round(6).to_string(),rows)


def explain(split):
    scores=pd.read_csv("Results/V104/"+split+"_scores.csv",index_col="date_enc")
    result=pd.read_csv("Results/V104/summary.csv")
    tag="train200" if split=="Train" else "validation"
    ref=result[(result.period==tag)&(result.name=="mean4")].iloc[0]
    y=pd.read_parquet(split+".parquet",columns=["date_enc","label"]).groupby("date_enc").label.agg(["sum","size"])
    f=scores.join(y).loc[50:]
    s=f.mean4.to_numpy()
    p,n=f[["sum","size"]].to_numpy().T.astype(float)
    i,j=np.triu_indices(len(p),1)
    d=p[i]*n[j]-p[j]*n[i]
    signed=d*np.sign(s[i]-s[j])
    pos=signed.clip(min=0).sum()
    neg=(-signed).clip(min=0).sum()
    denom=2*p.sum()*(n-p).sum()
    gain=pos/denom
    loss=neg/denom
    truth=p>n/2
    call=s>ref.cut
    assert abs(.5+gain-loss-ref.auc)<1e-12
    assert np.sum(call==truth)==ref.correct
    return dict(period=tag,pairs=len(i),correct_pairs=(signed>0).sum(),wrong_pairs=(signed<0).sum(),
                weighted_correct=pos/abs(d).sum(),gain=gain,loss=loss,auc=.5+gain-loss,
                tp=(truth&call).sum(),tn=(~truth&~call).sum(),fp=(~truth&call).sum(),fn=(truth&~call).sum())


if __name__=="__main__":
    audit()
    r=pd.DataFrame([explain(split) for split in ("Train","Validation")])
    r.to_csv(OUT/"pairs.csv",index=False)
    print(r.to_string(index=False))
