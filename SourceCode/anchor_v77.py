"""A frozen relative price anchor with near-price exchange controls."""
from pathlib import Path
import numpy as np
import pandas as pd
from retrieval_v65 import metrics
from review_v24 import TRAIN,PRIMARY,SHIFTS

OUT=Path("Results/V77")
def load():
    keys=["date_enc","Stk_enc","sample_id"]
    raw=pd.read_parquet("Train.parquet",columns=keys+["label"]).sort_values(keys[:2]).reset_index(drop=True)
    day=raw.groupby("date_enc").label.agg(["sum","size"])
    tick=pd.read_parquet("outputs/v19/Train_node.parquet",columns=keys+["tick_log","tick_unresolved","turn_grid"])
    ret=pd.read_parquet("outputs/v14/Train_features.parquet",columns=keys+["v_ret","v_missing"])
    for tab in [tick,ret]:
        for k in keys:
            np.testing.assert_array_equal(raw[k],tab[k])
    x=raw[keys[:2]].copy()
    x["z"]=tick.tick_log.where((tick.tick_unresolved==0)&(tick.tick_log>0)).astype(float)
    x["weight"]=np.expm1(tick.turn_grid.astype(float))
    x["r"]=np.log1p(ret.v_ret.where((ret.v_missing==0)&(ret.v_ret.abs()<.14999)).astype(float))
    return day,x


def fit(panel,origin):
    cut=origin-2
    h=panel[panel.date_enc.between(cut-19,cut)].copy()
    assert h.date_enc.nunique()==20
    h["path"]=h.groupby("Stk_enc").r.cumsum()
    h["level"]=h.z-h.path
    g=h.groupby("Stk_enc")
    stats=g[["r","level"]].count()
    keep=stats[(stats.r==20)&(stats.level>=15)].index
    h["estimated"]=g["level"].transform("median")+h.path
    h["mass"]=h.estimated*h.weight
    anchor=pd.DataFrame({"weighted":g.mass.sum()/g.weight.sum(),"flat":g.estimated.mean()})
    a=anchor.loc[keep].dropna().sort_values("weighted")
    rng=np.random.default_rng(771216+origin)
    base=a.weighted.to_numpy()
    # Immutable blocks of about one tenth of the universe each.
    groups=np.array_split(base,10)
    controls=np.column_stack([np.concatenate([rng.permutation(v) for v in groups]) for _ in range(99)])
    return a.index,np.column_stack([a.to_numpy(),controls])


def score(g,index,anchors):
    assert g.date_enc.nunique()==1 and "label" not in g
    v=g.set_index("Stk_enc").reindex(index)
    diff=v.z.to_numpy()[:,None]-anchors
    r=v.r.to_numpy()[:,None]
    ok=(abs(diff)<=np.log(1.5))&np.isfinite(r)
    before=diff-r
    net=((diff>0).astype(int)-(before>0))*ok
    value=-net.sum(0)/ok.sum(0)
    z=ok[:,0]
    near=z&(abs(before[:,0])<=np.log(1.03))
    far=z&~near
    up=(r[:,0]>0).astype(float)
    assert min(near.sum(),far.sum())>0
    return dict(cross=value[0],equal=value[1],holding=-(diff[z,0]>0).mean(),
                rev=-up[z].mean(),proximity=up[far].mean()-up[near].mean(),
                **{f"null{i}":p for i,p in enumerate(value[2:])}),dict(
                    eligible=z.sum(),n=len(g),near=near.sum(),up=(net[:,0]>0).sum(),down=(net[:,0]<0).sum())


def run():
    y,x=load()
    results,days,counts=[],[],[]
    for tag in PRIMARY+SHIFTS+["frozen"]:
        origin,a,b=TRAIN[tag]
        index,anchors=fit(x,origin)
        vals=[]
        for day,g in x[x.date_enc.between(a,b)].groupby("date_enc"):
            s,c=score(g,index,anchors)
            vals.append(s)
            counts.append(dict(period=tag,date_enc=day,stocks=len(index),**c))
        f=pd.DataFrame(vals,index=np.arange(a,b+1))
        t=y.loc[f.index]
        for k in f:
            m=metrics(f[k].to_numpy(),t["sum"].to_numpy(),t["size"].to_numpy())
            results.append(dict(period=tag,name=k,**m))
        days.append(f.reset_index(names="date_enc").assign(period=tag,fit_end=origin-2))
    pd.concat(days).to_csv(OUT/"daily.csv",index=False)
    pd.DataFrame(counts).to_csv(OUT/"coverage.csv",index=False)
    r=pd.DataFrame(results)
    r.to_csv(OUT/"folds.csv",index=False)
    main=r[r.period.isin(PRIMARY)]
    s=main.pivot(index="name",columns="period",values="auc").join(main.groupby("name").mean(numeric_only=True))
    s["shift"]=r[r.period.isin(SHIFTS)].groupby("name").auc.mean()
    s["frozen"]=r[r.period=="frozen"].set_index("name").auc
    null=s[s.index.str.startswith("null")].auc.to_numpy()
    s["beats"]=(s.auc.to_numpy()[:,None]>null).sum(1)
    s.to_csv(OUT/"summary.csv")
    print(s[~s.index.str.startswith("null")].round(6).to_string())
    print("null",np.quantile(null,[.05,.5,.95]))
    print(pd.DataFrame(counts).groupby("period").mean().round(2))


if __name__=="__main__":
    run()
