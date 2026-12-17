"""Train only: are event-stock differences visible within the same day?"""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("Results/V71")


def run():
    key=["date_enc","Stk_enc","sample_id"]
    a=pd.read_parquet("Train.parquet",columns=key+["label"])
    cols=["v_missing","v_pullback","v_bounce","v_range","v_ret"]
    b=pd.read_parquet("outputs/v14/Train_features.parquet",columns=key+cols)
    t=a.merge(b,on=key,validate="1:1")
    assert len(t)==len(a)==len(b)
    t=t.sort_values(["date_enc","Stk_enc"]).reset_index(drop=True)
    t["score"]=np.nan
    for start in (100,150,200):
        ix=t.date_enc.between(start,start+49)
        with np.load(f"outputs/v21/{start}.npz") as z:
            np.testing.assert_array_equal(t.loc[ix,"date_enc"],z["date"])
            np.testing.assert_array_equal(t.loc[ix,"label"],z["label"])
            t.loc[ix,"score"]=z["V21"]
    t=t[(t.v_missing==0)&(t.v_ret.abs()<.149999)&(t.v_range<.299999)]
    checks=pd.read_csv(OUT/"features.csv",index_col=0)
    daily=[]
    ranked=[]
    for d,g in t.groupby("date_enc"):
        row=dict(date_enc=d)
        ret,high,low,y=g[["v_ret","v_pullback","v_bounce","label"]].to_numpy(float).T
        for side,sign,gap in [("up",1,high),("down",-1,low)]:
            touch=abs(sign*ret+gap-.10)<=.00200001
            lock=touch & (gap<1e-6)
            opened=touch & ~lock
            assert checks.loc[d,"main_touch_"+side]==touch.sum()
            assert checks.loc[d,"main_lock_"+side]==lock.sum()
            if min(lock.sum(),opened.sum())<2:
                continue
            diff=sign*(y[lock,None]-y[opened][None,:])
            close=abs(ret[lock,None]-ret[opened][None,:])<=.01
            if d>=100:
                p=g.score.to_numpy()
                assert np.isfinite(p).all()
                order=sign*(p[lock,None]-p[opened][None,:])
                ranked.append(dict(date_enc=d,side=side,pairs=order.size,
                                   aligned=(order>0).sum(),discordant=(diff!=0).sum(),
                                   correct=(order*diff>0).sum()+.5*((order==0)&(diff!=0)).sum(),
                                   ideal=(diff>0).sum()))
            row[side]=diff.mean()
            row[side+"_close"]=diff[close].mean() if close.any() else np.nan
        daily.append(row)
    rank=pd.DataFrame(ranked)
    rank.to_csv(OUT/"v21_local.csv",index=False)
    print(rank.groupby("side").sum())
    f=pd.DataFrame(daily).set_index("date_enc").loc[100:249]
    f.to_csv(OUT/"local_daily.csv")
    rng=np.random.default_rng(7171)
    draws=[]
    for i in [100,150,200]:
        starts=rng.integers(50,size=(2000,10))
        draws.append(((starts[:,:,None]+np.arange(5))%50+i-100).reshape(2000,50))
    ix=np.concatenate(draws,axis=1)
    rows=[]
    for col in f:
        a=f[col].to_numpy()
        lo,hi=np.nanquantile(np.nanmean(a[ix],axis=1),[.025,.975])
        rows.append(dict(side=col,days=f[col].count(),mean=np.nanmean(a),low=lo,high=hi,
                         **{str(i):f.loc[i:i+49,col].mean() for i in [100,150,200]}))
    s=pd.DataFrame(rows)
    print(s.round(6).to_string(index=False))
    s.to_csv(OUT/"local.csv",index=False)


if __name__=="__main__":
    run()
