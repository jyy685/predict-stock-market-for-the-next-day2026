"""Replay the V79 equal-weight control and examine quiet prices. No old forecasts."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from retrieval_v65 import metrics
from equality_v79 import snapshot
OUT=Path("Results/V80")
QUIET=["open_flat","close_flat","body_flat"]


def panel(split):
    assert split in ("Train","Validation")
    keys=["date_enc","sample_id","Stk_enc"]
    r=pd.read_parquet(split+".parquet",columns=keys+["label","feature011"])
    y=r.groupby("date_enc").label.agg(["sum","size"])
    v=pd.read_parquet(f"outputs/v14/{split}_features.parquet",
              columns=keys+["v_missing","v_gap","v_pullback","v_bounce","v_range","v_ret"])
    g=pd.read_parquet(f"outputs/v19/{split}_node.parquet",columns=keys+["tick_log","tick_unresolved"])
    group=r.drop(columns="label").merge(v,on=keys,validate="1:1").merge(g,on=keys,validate="1:1")
    assert len(group)==len(r)==len(v)==len(g)
    rows,controls=[],[]
    for d,t in group.groupby("date_enc"):
        q,n=snapshot(t)
        rows.append(dict(date_enc=d,**q))
        good=t[(t.v_missing==0)&(t.tick_unresolved==0)&(t.tick_log>0)]
        controls.append(dict(date_enc=d,price=good.tick_log.median(),width=np.log(good.v_range.median())))
    f=pd.DataFrame(rows).set_index("date_enc")
    c=pd.DataFrame(controls).set_index("date_enc")
    np.testing.assert_array_equal(y.index,f.index)
    return f,c,y


def orient(h,t):
    est=[]
    for days in np.array_split(h.index.to_numpy(),3):
        u=t.loc[days,"sum"].to_numpy()
        v=t.loc[days,"size"].to_numpy()-u
        i,j=np.triu_indices(len(days),1)
        weights=(u[i]*v[j]-u[j]*v[i])/(2*u.sum()*v.sum())
        x=h.loc[days].to_numpy()
        est.append(weights@np.sign(x[i]-x[j]))
    return pd.Series(np.where(np.mean(est,axis=0)>=0,1,-1),index=h.columns)


def score(f,c,y,end,a,b,reduced=False):
    assert end<=a-2 and end<=248
    h=f.loc[:end]
    signs=orient(h,y.loc[:end])
    z=pd.DataFrame(index=f.index)
    for k in h:
        r=np.sort(h[k])
        z[k]=(np.searchsorted(r,f[k],"left")+np.searchsorted(r,f[k],"right"))/(2*len(r))-.5
    vals=z*signs
    s=pd.DataFrame(dict(all=vals.mean(1),quiet=-z[QUIET].mean(1),other=vals.drop(columns=QUIET).mean(1)))
    if not reduced:
        x=np.column_stack([np.ones(len(c)),c.to_numpy()])
        beta=np.linalg.lstsq(x[:end+1],s.quiet.loc[:end].to_numpy(),rcond=None)[0]
        s["fitted"]=x@beta
        s["residual"]=s.quiet-s.fitted
        for family in ["open","close","span","body","turn"]:
            s["omit_"+family]=vals.loc[:,~vals.columns.str.startswith(family+"_")].mean(1)
    return s.loc[a:b].round(10),signs


def run():
    f,c,y=panel("Train")
    v79=pd.read_csv("Results/V79/daily.csv",index_col="date_enc")
    rows,days,orientations=[],[],[]
    def evaluate(tag,end,a,b):
        s,signs=score(f,c,y,end,a,b,tag.startswith("validation"))
        if end==98 and b<=249:
            np.testing.assert_allclose(s["all"],v79.loc[a:b,"all"],atol=1e-10,rtol=0)
        orientations.append(dict(period=tag,end=end,**signs.to_dict()))
        days.append(s.assign(period=tag,fit_end=end))
        for k in s:
            t=y.loc[a:b]
            vals=metrics(s[k].to_numpy(),t["sum"].to_numpy(),t["size"].to_numpy())
            rows.append(dict(period=tag,end=end,name=k,**vals))
    for a in [100,150,200]:
        evaluate("original"+str(a),98,a,a+49)
        evaluate("expand"+str(a),a-2,a,a+49)
    for a in [125,175]:
        evaluate("shift"+str(a),98,a,a+49)
    evaluate("frozen",98,150,249)
    res=pd.DataFrame(rows)
    base=res[res.name=="all"].set_index("period").auc
    print(base.to_string())
    if min(base[["shift125","shift175","frozen"]].min(),base[base.index.str.startswith("expand")].mean())>.5:
        fv,cv,yv=panel("Validation")
        f,c,y=[pd.concat([u,v]) for u,v in [(f,fv),(c,cv),(y,yv)]]
        np.testing.assert_array_equal(f.index,np.arange(275))
        for end in [98,248]:
            evaluate("validation"+str(end),end,250,274)
    res=pd.DataFrame(rows)
    res.to_csv(OUT/"folds.csv",index=False)
    pd.DataFrame(orientations).to_csv(OUT/"orientation.csv",index=False)
    pd.concat(days).to_csv(OUT/"daily.csv")
    res["group"]=res.period.str.replace(r"^(original|expand|shift)\d+$",r"\1",regex=True)
    summary=res.groupby(["name","group"]).auc.mean().unstack()
    summary.to_csv(OUT/"summary.csv")
    print(summary.round(6).to_string())


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
