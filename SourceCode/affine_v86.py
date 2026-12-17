"""Streaming Train-only affine continuity audit. No labels."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

OUT = Path("Results/V86")
FIELDS = ["feature%03d" % i for i in range(15,343)]
DENSE = [k-15 for k in [16,72,163,269,323,324,339,341]]


def affine(x,y):
    ok = (x!=0)&(y!=0)
    n = ok.sum(0)
    m = n.clip(1)
    u = np.where(ok,x,0.).sum(0)/m
    v = np.where(ok,y,0.).sum(0)/m
    xx = np.where(ok,x-u,0.)
    yy = np.where(ok,y-v,0.)
    a = np.sqrt((xx*xx).sum(0)/m)
    b = np.sqrt((yy*yy).sum(0)/m)
    slope = b/a.clip(1e-14)
    good = (n>=100)&(a>1e-10)&(b>1e-10)
    return n,good,slope,v-u*slope


def stats(x,y,fit,idx,day):
    valid = (x!=0)&(y!=0)
    n,good,a,b = fit
    diff = abs(y-(x*a+b))/(1+abs(y))
    test = valid & good[None,:]
    return pd.DataFrame(dict(day=day,feature=np.array(FIELDS)[idx],n=len(x),fit_n=n,
           shared=valid.sum(0),changed=((x!=y)&valid).sum(0),
           zero_switch=((x==0)!=(y==0)).sum(0),identifiable=good,
           slope=np.where(good,a,np.nan),intercept=np.where(good,b,np.nan),
           bad=((diff>2e-6)&test).sum(0),bad_loose=((diff>2e-5)&test).sum(0),
           max_error=np.where(test,diff,0).max(0)))


def run():
    pf=pq.ParquetFile("Train.parquet")
    assert pf.num_row_groups==250
    rows,held=[],[]
    old=None
    for d in range(250):
        table=pf.read_row_group(d,columns=["date_enc","Stk_enc",*FIELDS],use_threads=False)
        dates=table["date_enc"].to_numpy()
        assert np.all(dates==d)
        keys=table["Stk_enc"].to_numpy()
        assert len(np.unique(keys))==len(keys)
        z=table.select(FIELDS).to_pandas(use_threads=False).to_numpy()
        assert np.isfinite(z).all()
        if old is not None:
            ids,i,j=np.intersect1d(previous,keys,return_indices=True,assume_unique=True)
            for k in range(0,len(FIELDS),64):
                chunk=slice(k,k+64)
                x=old[i,chunk].astype(float)
                y=z[j,chunk].astype(float)
                rows.append(stats(x,y,affine(x,y),chunk,d))
            x=old[:,DENSE][i].astype(float)
            y=z[:,DENSE][j].astype(float)
            for parity in [0,1]:
                side=ids%2==parity
                held.append(stats(x[~side],y[~side],affine(x[side],y[side]),DENSE,d).assign(fit_parity=parity))
        previous,old=keys,z
    r=pd.concat(rows,ignore_index=True)
    h=pd.concat(held,ignore_index=True)
    r.to_csv(OUT/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    h.to_csv(OUT/"heldout.csv",index=False)
    for name,z in [("full",r),("held",h)]:
        w=z[z.identifiable].copy()
        w["flag"]=w.bad>0
        w["mass"]=w.bad>=.1*w.shared
        daily=w.groupby("day").agg(fields=("feature","size"),n=("n","first"),flag=("flag","sum"),
                                  mass=("mass","sum"),shared=("shared","sum"),changed=("changed","sum"),
                                  zero_switch=("zero_switch","sum"),bad=("bad","sum"),
                                  bad_loose=("bad_loose","sum"),max_error=("max_error","max"))
        daily.to_csv(OUT/(name+"_daily.csv"))
        print(name,daily.nlargest(5,"bad").to_string(),flush=True)
        print(daily.drop(index=118).sum().to_string(),flush=True)
    r["flag"]=r.bad>0
    summary=r.groupby("feature").agg(days=("identifiable","sum"),flag=("flag","sum"),
             zero_switch=("zero_switch","sum"),shared=("shared","sum"),changed=("changed","sum"))
    summary=summary.join(r[r.day==118].set_index("feature")[["shared","changed","bad","bad_loose"]].add_prefix("update_"))
    summary.to_csv(OUT/"summary.csv")
    print(summary.loc[np.array(FIELDS)[DENSE]].to_string())


if __name__=="__main__":
    run()
