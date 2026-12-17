"""What exactly is industry_lag? Same-day identities and placebo size weights."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from event_v96 import panel,valid,HIST
from extreme_v108 import flags,auc,MAIN
from single_v110 import data
from flags_v92 import bins
OUT=Path("Results/V112")


def run():
    ind=np.load(HIST/"industry.npy")
    rows=[]
    x,f=data()
    for t,g in panel().groupby("date_enc"):
        lim=[f"up_lag{k}" for k in range(5)]
        h=g[valid(g)&(g[lim]>=0).all(axis=1)]
        ids=h.Stk_enc.to_numpy()
        names,c=np.unique(ind[t,ids],return_inverse=True)
        n=np.bincount(c)
        degree=n[c]-1
        b=h[lim].to_numpy(float)
        delta=b[:,0]-b[:,1]
        def cov(q):
            return degree@q/degree.sum()-q.mean()
        main=cov(delta)
        assert abs(main-f.at[t,"industry_lag"])<1e-10
        weighted=np.bincount(c,delta)
        means=weighted/n
        a=n-1
        less=(a@weighted-a*weighted)/(a@n-a*n)-(delta.sum()-weighted)/(len(delta)-n)
        cell=bins(h.feature012.to_numpy(),5)*5+bins(h.feature011.to_numpy(),5)
        expected=np.bincount(cell,delta)[cell]/np.bincount(cell)[cell]
        large=n[c]>=np.quantile(n[c],2/3)
        small=n[c]<=np.quantile(n[c],1/3)
        row=dict(date_enc=t,main=main,today=cov(b[:,0]),yesterday=-cov(b[:,1]),two=cov(b[:,0]-b[:,2]),
             three=cov(b[:,0]-b[:,3]),four=cov(b[:,0]-b[:,4]),
             raw=delta.mean(),equal=delta.mean()-means.mean(),third=delta[large].mean()-delta[small].mean(),
             drop=less[n.argmax()],pred=cov(expected),resid=cov(delta-expected),max_n=n.max())
        rng=np.random.default_rng(1121216+t)
        # Independent within-cell permutations of individual firms.
        idx=(cell[None,:]+rng.random((199,len(cell)))).argsort(1)[:,np.argsort(cell,kind="stable").argsort()]
        assert (cell[idx]==cell).all()
        perm=degree[idx]@delta/degree.sum()-delta.mean()
        w=a[rng.random((199,len(n))).argsort(1)]
        placebo=(w@weighted)/(w@n)-delta.mean()
        row.update({f"firm{k}":v for k,v in enumerate(perm)})
        row.update({f"group{k}":v for k,v in enumerate(placebo)})
        rows.append(row)
    d=pd.DataFrame(rows).set_index("date_enc")
    d.to_csv(OUT/"features.csv")
    res=[]
    for period,q in [("main",x.loc[100:]),("early",x.loc[:98])]+[(t,x.loc[t:t+49]) for t in MAIN]:
        u=q[flags(q.b)==0]
        y=flags(u.y.to_numpy())
        score=d.loc[u.index].to_numpy()
        def measure(event):
            p=event.sum()
            return (rankdata(score,axis=0).T@event.astype(float)-p*(p+1)/2)/(p*(len(y)-p))
        res.append(pd.DataFrame(dict(name=d.columns,period=period,risk=measure(y!=0),bull=measure(y==1),bear=measure(y==-1))))
    s=pd.concat(res)
    s.to_csv(OUT/"summary.csv",index=False)
    r=s[s.period=="main"].set_index("name")
    print(r[~r.index.str.startswith(("firm","group"))].round(5).to_string())
    checks=[]
    for col in ["firm","group"]:
        a=r.loc[r.index.str.startswith(col),"risk"]
        checks.append(dict(perm=col,mean=a.mean(),high=a.max(),wins=(a<r.at["main","risk"]).sum()))
    pd.DataFrame(checks).to_csv(OUT/"checks.csv",index=False)
    print(checks)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
