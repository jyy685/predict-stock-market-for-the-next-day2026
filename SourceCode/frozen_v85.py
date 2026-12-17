"""Train-only single-snapshot comparison against frozen valuation/tick reference."""
from valuation_v85 import data,KEY,OUT
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from retrieval_v65 import metrics
from review_v24 import PRIMARY,SHIFTS,TRAIN

def bucket(x,k):
    return np.floor(pd.Series(x).rank(pct=True).to_numpy()*(k-1e-8)).astype(int)

def diff(x,y,grp,match):
    n=np.bincount(grp[match],minlength=150)
    b=np.bincount(grp[match],weights=y[match],minlength=150)/n.clip(1)
    keep=x & (n[grp]>=3)
    return (y[keep]-b[grp[keep]]).mean() if keep.any() else np.nan,int(keep.sum())

def run():
    idx,z,r=data()
    cross=pd.read_csv(OUT/"pairs.csv")
    est=cross[cross.name=="PS"].set_index("day").reindex(range(250))
    val=pd.read_parquet("outputs/v19/Train_node.parquet",columns=KEY+["tick_log","tick_unresolved"])
    val=val[(val.tick_unresolved==0)&(val.tick_log>0)]
    tick=val.pivot(index="date_enc",columns="Stk_enc",values="tick_log").reindex(columns=idx).to_numpy()
    pb=z["PB"]+est.pb.to_numpy()[:,None]
    price=np.log(np.where(pb>0,pb,np.nan))-tick
    raw=pd.read_parquet("Train.parquet",columns=["date_enc","Stk_enc","feature011","feature012","label"])
    agg=raw.groupby("date_enc").label.agg(["size","sum"])
    def mat(col):
        return raw.pivot(index="date_enc",columns="Stk_enc",values=col).reindex(columns=idx).to_numpy()
    size,turn,y=[mat(k) for k in ["feature012","feature011","label"]]
    rows=[]
    for tag in PRIMARY+SHIFTS+["frozen"]:
        origin,a,b=TRAIN[tag]
        cutoff=origin-2
        q=price[cutoff-14:cutoff+1]
        assert len(q)==15 and est.mae.iloc[cutoff-14:cutoff+1].max()<1e-4
        aligned=q-np.nanmedian(q-q[-1],axis=1)[:,None]
        keep=np.isfinite(aligned).sum(0)>=10
        anchor=np.full(len(idx),np.nan)
        anchor[keep]=np.nanmedian(aligned[:,keep],axis=0)
        for d in range(a,b+1):
            if est.mae.iloc[d]>1e-4:
                continue
            delta=price[d]-anchor
            valid=np.isfinite(delta+size[d]+turn[d]+r[d]+y[d])&(size[d]!=0)&(turn[d]!=0)
            u=np.exp(delta[valid]-np.median(delta[valid]))
            neutral=abs(u-1)<=.005
            group=3*bucket(size[d,valid],5)+bucket(turn[d,valid],3)
            group2=group*10+bucket(r[d,valid],10)
            for name,mask in dict(event=(u>=1.05)&(u<=1.95),multiple=(abs(u-2)<=.005)).items():
                p,n=diff(mask,y[d,valid],group2,neutral)
                move,m=diff(mask,(r[d,valid]>0).astype(float),group,neutral)
                rows.append(dict(period=tag,fit_end=cutoff,day=d,name=name,active=valid.sum(),
                                  neutral=neutral.sum(),events=mask.sum(),matched=n,diff=p,signal=move,measured=m))
    daily=pd.DataFrame(rows)
    daily.to_csv(OUT/"local.csv",index=False)
    # Post hoc sensitivity to small matched pools.
    robust=[]
    for tag,g in daily[daily.name=="event"].groupby("period"):
        robust.append(dict(period=tag,days=len(g),minimum=g.matched.min(),weight_by_count=np.average(
            g["diff"],weights=g.matched),days20=(g.matched>=20).sum(),mean20=g.loc[g.matched>=20,"diff"].mean()))
    pd.DataFrame(robust).to_csv(OUT/"sensitivity.csv",index=False)
    out=[]
    for (tag,name),g in daily.groupby(["period","name"]):
        t=agg.loc[g.day]
        score=g.signal.fillna(0).to_numpy()
        m=metrics(score,t["sum"].to_numpy(),t["size"].to_numpy())
        out.append(dict(period=tag,name=name,days=len(g),local_days=g["diff"].count(),events=g.events.sum(),
                        matched=g.matched.sum(),diff=g["diff"].mean(),**m))
    f=pd.DataFrame(out)
    f.to_csv(OUT/"summary.csv",index=False)
    print(f.round(6).to_string(index=False))
    rng=np.random.default_rng(851216)
    summary=[]
    for name in ["event","multiple"]:
        draws=[]
        for tag in PRIMARY:
            x=daily.loc[(daily.period==tag)&(daily.name==name),"diff"].to_numpy()
            ix=(rng.integers(0,len(x),(1999,10,1))+np.arange(5))%len(x)
            draws.append(np.nanmean(x[ix.reshape(1999,50)[:,:len(x)]],axis=1))
        low,high=np.quantile(np.mean(draws,axis=0),[.025,.975])
        m=f[(f.name==name)&f.period.isin(PRIMARY)]
        summary.append(dict(name=name,local=m["diff"].mean(),low=low,high=high,market=m.auc.mean()))
    ci=pd.DataFrame(summary)
    print(ci.round(6).to_string(index=False))
    ci.to_csv(OUT/"ci.csv",index=False)

if __name__=="__main__":
    with threadpool_limits(1):
        run()
