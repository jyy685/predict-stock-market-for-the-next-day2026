"""Split forecast of next opening breadth and the change to the close."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from review_v24 import TRAIN, PRIMARY, SHIFTS
from retrieval_v65 import metrics
OUT=Path("Results/V69")
KEY=["date_enc","Stk_enc","sample_id"]
BASIC=["open","intra","breadth","prior","persistence","closing","vol","turn_imbalance"]


def panel(split):
    assert split in ("Train","Validation")
    a,b=(0,249) if split=="Train" else (250,274)
    keys=pd.read_parquet(split+".parquet",columns=KEY+["label"])
    price=pd.read_parquet(f"outputs/v14/{split}_features.parquet",
                  columns=KEY+["v_gap","v_intra","v_missing","v_ret"])
    assert len(keys)==len(price) and not keys.duplicated(KEY[:2]).any()
    r=keys.merge(price,on=KEY,how="left",validate="1:1")
    assert r.v_missing.notna().all()
    r["gap"]=np.where(r.v_missing==1,np.nan,.5+.5*np.sign(r.v_gap.where(abs(r.v_gap)>1e-5,0)))
    r["body"]=np.where(r.v_missing==1,np.nan,.5+.5*np.sign(r.v_intra))
    d=pd.read_parquet("outputs/market_v5/daily.parquet",
       columns=["breadth","persistence","closing","turn_imbalance",*[f"breadth{i}" for i in range(1,5)]],
       filters=[("date_enc",">=",a),("date_enc","<=",b)]).sort_index()
    np.testing.assert_array_equal(d.index,np.arange(a,b+1))
    d["prior"]=d[[f"breadth{i}" for i in range(1,5)]].mean(axis=1)
    g=r.groupby("date_enc")
    d["open"]=g.gap.mean()
    d["intra"]=g.body.mean()
    d["vol"]=g.v_intra.std()
    d=d[BASIC].copy()
    m=d.breadth-.5
    d["persistence_x_move"]=m*d.persistence
    d["alignment_x_move"]=m*np.sign(m*(d.prior-.5))
    assert np.isfinite(d.to_numpy()).all()
    targets=g.label.agg(["sum","size","mean"])
    if split=="Train":
        # Auxiliary targets are keyed to previous day, never included in d.
        f=r[["date_enc","Stk_enc","gap","v_ret"]].copy()
        f["date_enc"]-=1
        matched=keys.merge(f,on=KEY[:2],how="left",validate="1:1")
        t=matched.groupby("date_enc")
        targets["next_open"]=t.gap.mean()
        targets["matched"]=t.gap.count()
        good=matched.gap.notna()
        agree=(matched.v_ret.gt(0)==matched.label).where(good)
        targets["agreement"]=agree.astype(float).groupby(matched.date_enc).mean()
        assert targets.next_open.iloc[:-1].notna().all() and pd.isna(targets.next_open.iloc[-1])
    return d,targets


def forecast(x,t,q):
    assert x.index.max()+1<q.index.min()
    assert x.index.equals(t.index)
    u=t.next_open.to_numpy()
    y=t["mean"].to_numpy()
    sd=x.std(ddof=0)
    assert min(sd)>0
    a,b=[((v-x.mean())/sd).clip(-4,4) for v in (x,q)]
    def fit(target,k=1,cols=None):
        c=cols or list(a)
        return Ridge(alpha=len(x)*k).fit(a[c],target).predict(b[c])
    s=pd.DataFrame(index=q.index)
    s["direct"]=fit(y)
    s["opening"]=fit(u)
    s["split"]=s.opening+fit(y-u,4)
    s["direct_plain"]=fit(y,cols=BASIC)
    s["opening_plain"]=fit(u,cols=BASIC)
    s["breadth"]=q.breadth
    np.testing.assert_allclose(s.direct,s.opening+fit(y-u),rtol=0,atol=1e-12)
    return s


def evaluate(s,t,tag):
    rows=[]
    p=t["sum"].to_numpy()
    n=t["size"].to_numpy()
    for k in s:
        score=s[k].to_numpy()
        m=metrics(score,p,n)
        ref=roc_auc_score(np.tile([1,0],len(s)),np.repeat(score,2),sample_weight=np.column_stack([p,n-p]).ravel())
        np.testing.assert_allclose(m["auc"],ref,atol=1e-12,rtol=0)
        corr=dict(close_corr=s[k].corr(t["mean"]))
        if "next_open" in t:
            corr.update(open_corr=s[k].corr(t.next_open),
                        change_corr=s[k].corr(t["mean"]-t.next_open))
        rows.append(dict(period=tag,name=k,**m,**corr))
    return rows


def run():
    x,t=panel("Train")
    t.to_csv(OUT/"train_targets.csv")
    print("Matched share, consistency", (t.matched/t["size"]).iloc[:-1].mean(), t.agreement.mean())
    rows,days=[],[]
    for tag in PRIMARY+SHIFTS+["frozen"]:
        origin,a,b=TRAIN[tag]
        s=forecast(x.iloc[:origin-1],t.iloc[:origin-1],x.loc[a:b])
        rows.extend(evaluate(s,t.loc[a:b],tag))
        days.append(s.assign(period=tag,fit_end=origin-2))
    pd.concat(days).to_csv(OUT/"daily.csv")
    r=pd.DataFrame(rows)
    r.to_csv(OUT/"folds.csv",index=False)
    main=r[r.period.isin(PRIMARY)]
    a=main.pivot(index="name",columns="period",values="auc").join(main.groupby("name").mean(numeric_only=True))
    a["shift"]=r[r.period.isin(SHIFTS)].groupby("name").auc.mean()
    a["frozen"]=r[r.period=="frozen"].set_index("name").auc
    print(a.round(6).to_string())
    a.to_csv(OUT/"summary.csv")
    def passed(k):
        return min(a.loc[k,PRIMARY+["shift","frozen"]])>.5 and a.loc[k,"auc"]>=.55 and all(
            a.loc[k,j]>a.loc["direct",j] for j in ["auc","far"])
    if passed("opening") or passed("split"):
        q,v=panel("Validation")
        s=forecast(x.iloc[:249],t.iloc[:249],q)
        s.to_csv(OUT/"validation_daily.csv")
        result=pd.DataFrame(evaluate(s,v,"validation"))
        result.to_csv(OUT/"validation.csv",index=False)
        print(result)


if __name__=="__main__":
    run()
