"""Unlabelled cross-equation identification of valuation denominators."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
OUT=Path("Results/V89")
PAIRS=[(8,339),(8,341),(7,75),(7,72),(10,16),(10,15),(9,163),(9,192)]
CORE=[(8,341),(7,75),(10,15),(9,192)]
KEY=["date_enc","Stk_enc"]


def field(k):
    return f"feature{k:03d}"


def data():
    fields=[field(k) for k in sorted(set(sum([list(p) for p in PAIRS],[])+[12,324]))]
    r=pd.read_parquet("Train.parquet",columns=KEY+fields)
    t=pd.read_parquet("outputs/v19/Train_node.parquet",columns=KEY+["tick_log","tick_unresolved"])
    fp=pd.read_csv("Results/V87/affine.csv",index_col=0)
    x=r.merge(t,on=KEY,validate="1:1").join(fp[["a","b","c"]],on="date_enc")
    assert len(x)==len(t)==len(r) and "label" not in x
    x["cap"]=x.feature012.astype(float)-x.a
    x["total"]=np.rint(np.exp(x.tick_log.astype(float)))/1000*(x.b+x.c*x.feature324.astype(float))
    x["ok"]=((x.cap-x.total).abs()<1e-6)&(x.tick_unresolved==0)&(x.feature324!=0)&(x.feature012!=0)&(x.tick_log>0)
    return x


def test(g,i,j,rng):
    x=g[field(i)].astype(float)
    y=g[field(j)].astype(float)
    ok=(x!=0)&(y!=0)&y.notna()&g.ok
    m=g.cap[ok].to_numpy()
    val=x[ok].to_numpy()
    fin=y[ok].to_numpy()
    z=np.column_stack([val,fin,np.ones(len(m)),m])
    q=val*fin
    even=(g.Stk_enc[ok].to_numpy()%2==0)
    picks=rng.choice(np.where(even)[0],(180,4))
    picks=picks[abs(np.linalg.det(z[picks]))>1e-11]
    trials=np.linalg.solve(z[picks],q[picks,None])[:,:,0]
    trials=trials[abs(trials[:,3])>1e-10]
    err=abs(z[even]@trials.T-q[even,None])/m[even,None]/abs(trials[:,3])
    c=trials[np.argmin(np.quantile(err,.25,axis=0))]
    agree=even&(abs(z@c-q)<1e-4*abs(c[3])*m)
    if agree.sum()>60:
        c=np.linalg.lstsq(z[agree]/m[agree,None],q[agree]/m[agree],rcond=None)[0]
    u,v,w,h=c
    def gap(a,b,s):
        return abs((a*b-u*a-v*b-w)/h-s)/s
    ids=np.flatnonzero(~even)
    ids=ids[np.argsort(m[ids])]
    fake=np.concatenate([rng.permutation(block) for block in np.array_split(ids,10)])
    actual=gap(val[ids],fin[ids],m[ids])
    shuffled=gap(val[ids],fin[fake],m[ids])
    return dict(x=i,y=j,n=len(ids),x_zero=v,y_zero=u,h=h,restriction=abs((u*v+w)/h),
                matched=(actual<1e-4).sum(),shuffled=(shuffled<1e-4).sum(),
                median=np.median(actual),p90=np.quantile(actual,.90),rate=np.mean(actual<1e-4))


def run():
    x=data()
    rng=np.random.default_rng(891216)
    stock=[field(j) for _,j in CORE]
    old=x[x.date_enc==116].set_index("Stk_enc")[stock]
    rows=[]
    for day,g in x.groupby("date_enc"):
        for i,j in PAIRS:
            rows.append(dict(date_enc=day,reference="current",**test(g,i,j,rng)))
        if day>=118:
            v=g.copy()
            for k in stock:
                v[k]=v.Stk_enc.map(old[k])
            for i,j in CORE:
                rows.append(dict(date_enc=day,reference="freeze116",**test(v,i,j,rng)))
    r=pd.DataFrame(rows)
    r["period"]=np.select([r.date_enc<118,r.date_enc<242],["A","B"],default="C")
    r.to_csv(OUT/"daily.csv",index=False)
    k=r.groupby(["reference","x","y","period"])
    s=k[["n","matched","shuffled"]].sum().join(k[["median","p90","restriction"]].median())
    s["fraction"]=s.matched/s.n
    s["fake"]=s.shuffled/s.n
    s["min_day"]=k.rate.min()
    s.to_csv(OUT/"summary.csv")
    print(s.loc["current"][["fraction","fake","min_day","median"]].round(7).to_string())
    print(s.loc["freeze116"].fraction.round(6))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
