"""Audit held-profit ratios with anchor placebos and a rebuilt-path diagnostic."""
from pathlib import Path
import numpy as np
import pandas as pd
from anchor_v77 import fit,load,PRIMARY,SHIFTS,TRAIN,metrics

OUT=Path("Results/V78")


def levels(g,index,anchors):
    z=g.set_index("Stk_enc").reindex(index)
    d=z.z.to_numpy()[:,None]-anchors
    good=(abs(d)<=np.log(1.5))&np.isfinite(z.r.to_numpy())[:,None]
    holding=-((d>0)&good).sum(0)/good.sum(0)
    return dict(holding=holding[0],flat=holding[1],price=-g.z.median(),
                relative=-np.median(d[good[:,0],0]),breadth=g.r.gt(0).mean(),
                **{"null"+str(k):v for k,v in enumerate(holding[2:])})


def batch(scores,p,n):
    i,j=np.triu_indices(scores.shape[1],1)
    out=[]
    for k in range(0,len(p),128):
        a=scores[k:k+128]
        pos=p[k:k+128]
        neg=n[k:k+128]-pos
        num=((pos[:,i]*neg[:,j]-pos[:,j]*neg[:,i])*np.sign(a[:,i]-a[:,j])).sum(1)
        out.extend(.5+.5*num/(pos.sum(1)*neg.sum(1)))
    return np.array(out)


def path_test(panel,y,origin):
    # At forecast t use cumulative log return only through t. This is a diagnostic.
    inc=panel.groupby("date_enc").r.mean().loc[origin+1:origin+49].to_numpy()
    q=y.loc[origin:origin+48]
    rng=np.random.default_rng(origin+781216)
    ix=np.vstack([np.arange(49),rng.random((1999,49)).argsort(1)])
    p=q["sum"].to_numpy()[ix]
    n=q["size"].to_numpy()[ix]
    def cum(a):
        return -np.column_stack([np.zeros(len(a)),np.cumsum(a,axis=1)[:,:-1]])
    scores=cum(inc[ix])
    fixed=np.broadcast_to(scores[:1],scores.shape)
    same=batch(fixed,p,n)
    rebuilt=batch(scores,p,n)
    np.testing.assert_allclose(rebuilt[0],metrics(scores[0],p[0],n[0])["auc"])
    return pd.DataFrame(dict(fixed=same,rebuilt=rebuilt,origin=origin,draw=np.arange(len(p))))


def run():
    y,x=load()
    master=pd.read_csv("Results/V77/daily.csv").set_index(["period","date_enc"])
    rows,records,paths=[],[],[]
    for tag in PRIMARY+SHIFTS+["frozen"]:
        origin,a,b=TRAIN[tag]
        if tag in PRIMARY:
            paths.append(path_test(x,y,origin))
        idx,ref=fit(x,origin)
        f=pd.DataFrame([dict(date_enc=t,**levels(g,idx,ref))
             for t,g in x[x.date_enc.between(a,b)].groupby("date_enc")]).set_index("date_enc")
        np.testing.assert_allclose(f.holding,master.loc[tag].holding)
        t=y.loc[f.index]
        records.append(f.assign(period=tag))
        for k in f:
            rows.append(dict(period=tag,name=k,**metrics(f[k].to_numpy(),t["sum"].to_numpy(),t["size"].to_numpy())))
    pd.concat(records).to_csv(OUT/"daily.csv")
    r=pd.DataFrame(rows)
    r.to_csv(OUT/"folds.csv",index=False)
    main=r[r.period.isin(PRIMARY)]
    s=main.pivot(index="name",columns="period",values="auc").join(main.groupby("name").mean(numeric_only=True))
    s["shift"]=r[r.period.isin(SHIFTS)].groupby("name").auc.mean()
    s["frozen"]=r[r.period=="frozen"].set_index("name").auc
    s.to_csv(OUT/"summary.csv")
    null=s[s.index.str.startswith("null")]
    display=s[~s.index.str.startswith("null")].copy()
    display.loc["null_mean"]=null.mean()
    print(display.round(6).to_string())
    print("beats",int((s.loc["holding","auc"]>null.auc).sum()))
    path=pd.concat(paths)
    path.to_csv(OUT/"diagnostic.csv",index=False)
    q=path.groupby("draw")[["fixed","rebuilt"]].mean()
    print(q.iloc[0],q.iloc[1:].quantile([.025,.5,.975]),q.iloc[1:].mean(),(q.iloc[1:]>=q.iloc[0]).mean())


if __name__=="__main__":
    run()
