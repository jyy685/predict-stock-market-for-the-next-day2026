"""Largest compatible affine subsets around the 117-118 statement switch."""
from pathlib import Path
import numpy as np
import pandas as pd
from affine_v86 import OUT,FIELDS,DENSE


def test(x,y,a,b):
    return abs(y-(a*x+b))<=2e-6*(1+abs(y))


def estimate(x,y,rng):
    i,j=rng.integers(len(x),size=(2,1024))
    keep=abs(x[i]-x[j])>1e-5
    i,j=i[keep],j[keep]
    slopes=(y[i]-y[j])/(x[i]-x[j])
    intercepts=y[i]-slopes*x[i]
    best=0
    for a,b in zip(slopes,intercepts):
        if a<=0:
            continue
        hits=test(x,y,a,b)
        if hits.sum()>best:
            best=hits.sum()
            p,q=a,b
    assert best>=2
    for _ in range(3):
        pick=test(x,y,p,q)
        a,b=np.polyfit(x[pick],y[pick],1)
        if a<=0 or test(x,y,a,b).sum()<best:
            break
        p,q=a,b
        best=test(x,y,p,q).sum()
    return p,q,int(best)


def run():
    keys=["date_enc","Stk_enc"]
    cols=[FIELDS[i] for i in DENSE]
    data=pd.read_parquet("Train.parquet",columns=keys+cols,filters=[("date_enc","in",[117,118])])
    rng=np.random.default_rng(861217)
    df=data.set_index(keys).sort_index()
    rows=[]
    for k in cols:
        g=pd.concat([df.loc[117,k],df.loc[118,k]],axis=1).dropna()
        g=g[g.ne(0).all(1)]
        x,y=g.to_numpy(float).T
        for t in [0,1]:
            h=g.index.to_numpy()%2==t
            a,b,best=estimate(x[h],y[h],rng)
            actual=test(x[~h],y[~h],a,b).sum()
            fake=np.mean([test(x[~h],rng.permutation(y[~h]),a,b).sum() for _ in range(99)])
            rows.append(dict(feature=k,fit_parity=t,slope=a,bias=b,nfit=h.sum(),fit=best,
                             n=(~h).sum(),compatible=actual,shuffled=fake))
    s=pd.DataFrame(rows)
    s.to_csv(OUT/"subset.csv",index=False)
    summary=s.groupby("feature")[["n","compatible","shuffled"]].sum()
    summary["share"]=summary.compatible/summary.n
    print(summary.to_string())


if __name__=="__main__":
    run()
