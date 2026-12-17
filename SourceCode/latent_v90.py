"""Compare ratios visible on day 0 with statement versions. No market labels."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from valuation_v85 import fit,COLS
OUT=Path("Results/V90")
REPORT={"PE":75,"PB":341,"PCF":192,"PS":15}
RATIOS={"earn_equity":("PE","PB"),"earn_sales":("PE","PS"),
        "sales_equity":("PS","PB"),"cash_equity":("PCF","PB")}


def inputs(start):
    cols=["Stk_enc","date_enc","sample_id",*COLS.values(),"feature269"]+[f"feature{k:03d}" for k in REPORT.values()]
    r=pd.read_parquet("Train.parquet",columns=cols,filters=[("date_enc","in",[start,start+1])])
    price=pd.read_parquet("outputs/v14/Train_features.parquet",columns=["date_enc","sample_id","v_ret","v_missing"],
                          filters=[("date_enc","==",start+1)])
    first=r[r.date_enc==start].set_index("Stk_enc")
    second=r[r.date_enc==start+1].merge(price,on=["date_enc","sample_id"],validate="1:1").set_index("Stk_enc").reindex(first.index)
    assert "label" not in first and "label" not in second
    ratios=pd.DataFrame(index=first.index)
    offsets={}
    for k,col in COLS.items():
        a=first[col].to_numpy(float)
        b=second[col].to_numpy(float)
        ret=second.v_ret.to_numpy(float)
        good=(first.index%2==0)&(a!=0)&(b!=0)&np.isfinite(b+ret)&(abs(ret)<.14999)&(second.v_missing.to_numpy()==0)
        z=np.column_stack([a*(1+ret),ret,np.ones(len(ret))])
        coef=fit(z[good],b[good])
        offsets[k]=coef[1]/coef[0]
        ratios[k]=np.where(a==0,np.nan,a+offsets[k])
    for name,(a,b) in RATIOS.items():
        ratios[name]=ratios[b]/ratios[a]
    return first,ratios,offsets


def compare(r,u,v,ids,assets,rng):
    good=np.isfinite(r+u+v+assets)&(u!=0)&(v!=0)&(r>0)
    q=r[good]
    a=u[good]
    b=v[good]
    even=(ids[good]%2==0)
    z=np.column_stack([q*b,q,np.ones(len(q))])
    use=even&(abs(a)<1)&(abs(b)<1)&(q<np.median(q)*10)
    for _ in range(7):
        co=np.linalg.lstsq(z[use],a[use],rcond=None)[0]
        err=abs(z@co-a)
        use=even&(err<3*np.median(err[even])+1e-9)
    hold=np.flatnonzero(~even)
    hold=hold[np.argsort(assets[good][hold])]
    shuffle=np.concatenate([rng.permutation(g) for g in np.array_split(hold,10)])
    alt=abs(co[0]*q[shuffle]*b[hold]+co[1]*q[shuffle]+co[2]-a[hold])
    implied=(a[hold]-co[2])/(co[0]*b[hold]+co[1])
    return dict(n=len(hold),median=np.median(err[hold]),p90=np.quantile(err[hold],.9),
                close=(err[hold]<1e-4).mean(),fake_median=np.median(alt),fake_close=(alt<1e-4).mean(),
                rho=spearmanr(q[hold],implied).statistic,rho_fake=spearmanr(q[shuffle],implied).statistic)


def run():
    first,r,offsets=inputs(0)
    r.to_csv(OUT/"ratios.csv")
    pd.Series(offsets).to_csv(OUT/"offsets.csv")
    cols=["Stk_enc",*[f"feature{k:03d}" for k in REPORT.values()]]
    now=pd.read_parquet("Train.parquet",columns=cols,filters=[("date_enc","==",118)]).set_index("Stk_enc").reindex(first.index)
    calibration=pd.read_csv("Results/V89/daily.csv")
    zero=calibration[(calibration.date_enc==118)&(calibration.reference=="current")].set_index("y").y_zero
    test=[]
    rng=np.random.default_rng(901216)
    for tag,h in [("old",first),("new",now)]:
        for name,(a,b) in RATIOS.items():
            u=h[f"feature{REPORT[a]:03d}"].to_numpy(float)
            v=h[f"feature{REPORT[b]:03d}"].to_numpy(float)
            res=compare(r[name].to_numpy(),u,v,r.index.to_numpy(),first.feature269.to_numpy(),rng)
            test.append(dict(statement=tag,name=name,**res))
    rows=[]
    for name,k in REPORT.items():
        v=now[f"feature{k:03d}"].to_numpy(float)
        use=np.isfinite(v)&(v!=0)&(first.index%2==1)
        present=first[COLS[name]].to_numpy()[use]!=0
        positive=v[use]>zero[k]
        rows.append(dict(name=name,n=use.sum(),tp=sum(present&positive),tn=sum(~present&~positive),
                         fp=sum(present&~positive),fn=sum(~present&positive),acc=np.mean(positive==present)))
    for name,data in [("comparison",test),("presence",rows)]:
        t=pd.DataFrame(data)
        t.to_csv(OUT/(name+".csv"),index=False)
        print(t.round(7).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
