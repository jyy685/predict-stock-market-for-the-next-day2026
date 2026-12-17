"""Train-only, unlabelled affine calibration of share capital and float market value."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

OUT=Path("Results/V87")
KEY=["date_enc","Stk_enc","sample_id"]
TOL=1e-5


def panel(split="Train"):
    if split not in {"Train","Validation"}:
        raise ValueError("historical panels only")
    raw=pd.read_parquet(split+".parquet",columns=KEY+["feature012","feature324","feature011","up_lag0"])
    tick=pd.read_parquet("outputs/v19/"+split+"_node.parquet",columns=KEY+["tick_log","tick_unresolved","turn_grid","liq_grid"])
    ret=pd.read_parquet("outputs/v14/"+split+"_features.parquet",columns=KEY+["v_ret","v_gap","v_intra","v_range","v_missing"])
    frame=raw.merge(tick,on=KEY,validate="1:1").merge(ret,on=KEY,validate="1:1").sort_values(KEY[:2]).reset_index(drop=True)
    assert len(frame)==len(raw)==len(tick)==len(ret)
    frame["price"]=np.rint(np.exp(frame.tick_log.astype(float)))/1000
    frame["turn"]=np.rint(np.expm1(frame.turn_grid.astype(float)))
    frame["liq"]=np.rint(np.expm1(frame.liq_grid.astype(float)))
    return frame


def valid(g):
    return (g.tick_unresolved==0)&(g.tick_log>0)&(g.feature324!=0)&(g.feature012!=0)&(g.v_missing==0)


def estimate(g,seed):
    assert "label" not in g and g.date_enc.nunique()==1
    rng=np.random.default_rng(seed)
    m,b,d=g[["feature012","feature324","price"]].to_numpy(float).T
    z=np.column_stack([np.ones(len(m)),d,d*b])
    # Three point fits. All fitting, including screening, uses even IDs only.
    even=np.where((g.Stk_enc.to_numpy()%2==0)&valid(g).to_numpy())[0]
    idx=rng.choice(even,(1000,3))
    idx=idx[abs(np.linalg.det(z[idx]))>.0001]
    trials=np.linalg.solve(z[idx],m[idx,None])[:,:,0]
    trials=trials[(trials[:,0]<0)&(trials[:,1]>0)&(trials[:,2]>0)]
    scan=rng.choice(even,400,replace=False)
    err=np.abs(z[scan]@trials.T-m[scan,None])
    coef=trials[(err<1e-6).sum(0).argmax()]
    for tol in [1e-5,1e-6,2e-7,1e-7]:
        agreed=even[abs(z[even]@coef-m[even])<=tol]
        if len(agreed)<80:
            raise ValueError("too few inliers")
        coef=np.linalg.lstsq(z[agreed],m[agreed],rcond=None)[0]
    return coef


def run():
    frame=panel()
    audit=[]
    for day,g in frame.groupby("date_enc"):
        a,b,c=estimate(g,871216)
        a2,b2,c2=estimate(g,872216)
        h=g.loc[valid(g)&(g.Stk_enc%2==1)].sort_values("price")
        m,s,d=h[["feature012","feature324","price"]].to_numpy(float).T
        resid=abs(a+d*(b+c*s)-m)
        idx=np.arange(len(m))
        fake=np.concatenate([np.random.default_rng(10000*day+j).permutation(q) for j,q in enumerate(np.array_split(idx,10))])
        e=abs(a+d*(b+c*s[fake])-m)
        ratio=(m-a)/(d*(b+c*s))
        audit.append(dict(date_enc=day,a=a,b=b,c=c,origin_B=-b/c,n=len(h),
                    exact=(resid<1e-7).sum(),match=(resid<TOL).sum(),fake=(e<TOL).sum(),
                    near=((ratio>.98)&(ratio<1.02)).mean(),negative=(m<=a).sum(),
                    neg_cap=(b+c*s<=0).sum(),diff=max(abs(a-a2),abs(b-b2),abs(c-c2)),
                    median_ratio=np.median(ratio),twice=(abs(ratio-2)<.01).mean()))
    r=pd.DataFrame(audit)
    r.to_csv(OUT/"affine.csv",index=False)
    print(r[["n","exact","match","fake","near","negative","neg_cap","diff","median_ratio","twice"]].agg(
        ["min","mean","median","max"]).round(8).T)
    print(r[["n","exact","match","fake"]].sum())


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
