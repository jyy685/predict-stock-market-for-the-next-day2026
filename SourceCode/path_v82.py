"""Rebuild 199-day paths and sample 16 well-separated dates, using Train only."""
from pathlib import Path
import numpy as np
import pandas as pd
from anchor_v77 import fit,load
from levels_v78 import batch
from quiet_v80 import orient,QUIET
from micro_v81 import rank,ODD
from stress_v14 import sample_dates
from sklearn.metrics import roc_auc_score
OUT=Path("Results/V82")


def run():
    y,x=load()
    idx,ref=fit(x,50)
    days=np.arange(50,249)
    f=pd.read_csv("Results/V79/features.csv",index_col=0).drop(columns="n")
    h=f.iloc[:49]
    orientations=orient(h,y.loc[:48])
    scores=pd.DataFrame({k:rank(h[k],f[k]) for k in f},index=f.index)
    signed=scores*orientations
    df=pd.DataFrame(dict(all20=signed.mean(1),activity=signed.drop(columns=ODD).mean(1),
                    quiet=-scores[QUIET].mean(1))).loc[days].round(10)
    levels=[]
    for day,g in x[x.date_enc.between(50,248)].groupby("date_enc"):
        z=g.set_index("Stk_enc").reindex(idx)
        diff=z.z.to_numpy()-ref[:,0]
        keep=np.isfinite(z.r.to_numpy())&(abs(diff)<=np.log(1.5))
        levels.append(dict(date_enc=day,holding=-(diff[keep]>0).mean(),price=-g.z.median()))
    df=df.join(pd.DataFrame(levels).set_index("date_enc"),validate="1:1")
    assert np.isfinite(df.to_numpy()).all()
    t=y.loc[days]
    p=t["sum"].to_numpy()
    n=t["size"].to_numpy()
    inc=x.groupby("date_enc").r.mean().loc[51:249].to_numpy()
    rng=np.random.default_rng(821216)
    ids=sample_dates(rng,len(days),16,5000,5)[0]
    order=rng.random((len(ids),len(days))).argsort(1)
    def pre(v):
        c=np.cumsum(v,axis=-1)
        return -np.column_stack([np.zeros(len(c)),c[:,:-1]])
    df["index_diagnostic"]=pre(inc[None,:])[0]
    df.to_csv(OUT/"daily.csv")
    rows={}
    for k in df:
        u=df[k].to_numpy()[ids]
        a=batch(u,p[ids],n[ids])
        for i in [0,-1]:
            ref_auc=roc_auc_score(np.tile([1,0],16),np.repeat(u[i],2),
                           sample_weight=np.column_stack([p[ids[i]],(n-p)[ids[i]]]).ravel())
            np.testing.assert_allclose(a[i],ref_auc,rtol=0,atol=1e-12)
        rows[k]=a
    p2,n2=[np.take_along_axis(v[order],ids,axis=1) for v in [p,n]]
    rows["fixed_wrong"]=batch(df.index_diagnostic.to_numpy()[ids],p2,n2)
    rows["rebuilt"]=batch(np.take_along_axis(pre(inc[order]),ids,axis=1),p2,n2)
    sample=rng.integers(0,len(days),size=order.shape)
    p3,n3=[np.take_along_axis(v[sample],ids,axis=1) for v in [p,n]]
    rows["rebuilt_iid"]=batch(np.take_along_axis(pre(inc[sample]),ids,axis=1),p3,n3)
    d=pd.DataFrame(rows)
    d.to_csv(OUT/"draws.csv",index=False)
    table=d.quantile([.05,.5,.95]).T
    table["mean"]=d.mean()
    table["over_half"]=(d>.5).mean()
    print(table.round(6).to_string())
    table.to_csv(OUT/"summary.csv")


if __name__=="__main__":
    run()
