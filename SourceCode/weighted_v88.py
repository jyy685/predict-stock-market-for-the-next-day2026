"""Float cap reconstruction audit and lead-lag tests. No previous-day lookup for scoring."""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from affine_v87 import panel,valid
from review_v24 import TRAIN,PRIMARY,SHIFTS
from retrieval_v65 import metrics
OUT=Path("Results/V88")


def support(df,params):
    x=df[["date_enc","Stk_enc","feature012","v_ret","v_missing"]].copy()
    x=x[(x.feature012!=0)&(x.v_missing==0)&(abs(x.v_ret)<.14999)].copy()
    x["cap"]=x.feature012.astype(float)-x.date_enc.map(params.a)
    x["minimum"]=x.feature012-x.groupby("date_enc").feature012.transform("min")
    x["rank"]=x.groupby("date_enc").feature012.rank(pct=True)
    before=x[["date_enc","Stk_enc","cap","minimum","rank"]].copy()
    before.date_enc+=1
    paired=x.merge(before,on=["date_enc","Stk_enc"],suffixes=("","_prev"),validate="1:1")
    paired=paired[(paired.minimum>0)&(paired.minimum_prev>0)]
    rows=[]
    for date,g in paired.groupby("date_enc"):
        for k in ["cap","minimum","rank"]:
            move=np.log(g[k].to_numpy(float)/g[k+"_prev"].to_numpy(float))-np.log1p(g.v_ret.to_numpy(float))
            residual=abs(move-np.median(move))
            rows.append(dict(date_enc=date,method=k,n=len(g),scale=np.median(move),
                    median=np.median(residual),p90=np.quantile(residual,.9),
                    tight=(residual<.0001).mean(),large=(residual>.01).mean()))
    diag=pd.DataFrame(rows)
    diag.to_csv(OUT/"continuity.csv",index=False)
    print(diag.groupby("method").mean().round(7))


def snapshot(g,param):
    assert "label" not in g and g.date_enc.nunique()==1
    g=g[(g.v_missing==0)&(g.v_ret.abs()<.14999)&(g.feature012!=0)&(g.up_lag0>=0)].sort_values("feature012")
    m,r,u,o,b,t=g[["feature012","v_ret","up_lag0","v_gap","v_intra","turn"]].to_numpy(float).T
    w=(m-param.a)/(1+r)
    assert np.min(w)>0
    def lead(z,v=u):
        return z@(v-v.mean())/z.sum(axis=-1)
    capital=g.feature324.to_numpy(float)
    ratio=(m-param.a)/(g.price.to_numpy(float)*(param.b+param.c*capital))
    ok=valid(g).to_numpy()
    low=ok & (ratio>.1)&(ratio<.75)
    free=ok & (abs(ratio-1)<.01)
    assert low.sum()>20 and free.sum()>20
    base=dict(lead=lead(w),weighted=w@u/w.sum(),equal=u.mean(),ret=lead(w,r),
              gap=lead(w,np.sign(o)),intra=lead(w,np.sign(b)),rank=lead(rankdata(m)),
              minimum=lead((m-m.min())/(1+r)),flow=lead(w*t),restricted=u[low].mean()-u[free].mean())
    rng=np.random.default_rng(881216)
    k=np.arange(len(w))*10//len(w)
    perm=(rng.random((99,len(w)))+k).argsort(1)
    assert np.all(k[perm]==k)
    null=lead(w[perm])
    return dict(**base,**{f"null{i}":z for i,z in enumerate(null)})


def run():
    df=panel()
    params=pd.read_csv("Results/V87/affine.csv",index_col=0)
    support(df,params)
    f=pd.DataFrame([dict(date_enc=d,**snapshot(g,params.loc[d])) for d,g in df.groupby("date_enc")]).set_index("date_enc")
    assert np.isfinite(f.to_numpy()).all()
    f.to_csv(OUT/"daily.csv")
    y=pd.read_parquet("Train.parquet",columns=["date_enc","label"]).groupby("date_enc").label.agg(["sum","size"])
    rows=[]
    for tag in PRIMARY+SHIFTS+["frozen"]:
        _,a,b=TRAIN[tag]
        q=f.loc[a:b]
        t=y.loc[q.index]
        for k in q:
            res=metrics(q[k].to_numpy(),t["sum"].to_numpy(),t["size"].to_numpy())
            rows.append(dict(period=tag,name=k,**res))
    r=pd.DataFrame(rows)
    r.to_csv(OUT/"folds.csv",index=False)
    main=r[r.period.isin(PRIMARY)]
    s=main.pivot(index="name",columns="period",values="auc").join(main.groupby("name").mean(numeric_only=True))
    s["shift"]=r[r.period.isin(SHIFTS)].groupby("name").auc.mean()
    s["frozen"]=r[r.period=="frozen"].set_index("name").auc
    null=s[s.index.str.startswith("null")].auc
    s.to_csv(OUT/"summary.csv")
    print(s[~s.index.str.startswith("null")].round(6).to_string())
    print("lead beats",sum(null<s.loc["lead","auc"]),null.mean())


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
