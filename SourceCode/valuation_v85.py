"""V85. Ratio invariance and calendar discontinuities. Train features only."""
import numpy as np
import pandas as pd
from pathlib import Path
from threadpoolctl import threadpool_limits
OUT=Path("Results/V85")
COLS={"PE":"feature007","PB":"feature008","PCF":"feature009","PS":"feature010"}
KEY=["date_enc","Stk_enc","sample_id"]

def data():
    z=pd.read_parquet("Train.parquet",columns=KEY+list(COLS.values()))
    r=pd.read_parquet("outputs/v14/Train_features.parquet",columns=KEY+["v_ret","v_missing"])
    x=z.merge(r,on=KEY,validate="1:1").sort_values(KEY[:2])
    assert len(x)==len(r)==len(z) and x.date_enc.max()==249 and "label" not in x
    arrays={k:x.pivot(index="date_enc",columns="Stk_enc",values=v) for k,v in COLS.items()}
    r=x.pivot(index="date_enc",columns="Stk_enc",values="v_ret").where(
        x.pivot(index="date_enc",columns="Stk_enc",values="v_missing")==0)
    stock=r.columns.to_numpy()
    return stock,{k:v.replace(0,np.nan).to_numpy(float) for k,v in arrays.items()},r.to_numpy(float)

def fit(x,y):
    m=(np.abs(y)<1)&(np.abs(x[:,0])<1)
    assert m.sum()>100
    for _ in range(7):
        b=np.linalg.lstsq(x[m],y[m],rcond=None)[0]
        res=abs(x@b-y)
        m=res<3*np.median(res)+1e-10
    return b

def adjacent(idx,z,r):
    records=[]
    for name,t in z.items():
        for day in range(1,250):
            a,b,c=t[day-1],t[day],r[day]
            mask=np.isfinite(a+b+c)&(abs(c)<.14999)
            x=np.column_stack([a*(1+c),c,np.ones(len(idx))])
            par=fit(x[mask & (idx%2==0)],b[mask & (idx%2==0)])
            hold=mask&(idx%2==1)
            err=abs(x[hold]@par-b[hold])
            rng=np.random.default_rng(85000+day)
            null=rng.permutation(c[hold])
            fake=abs(par[0]*a[hold]*(1+null)+par[1]*null+par[2]-b[hold])
            records.append(dict(name=name,day=day,n=hold.sum(),a=par[0],b=par[1],c=par[2],
                    zero_prior=par[1]/par[0],zero=par[1]-par[2],mae=np.median(err),q90=np.quantile(err,.9),
                    over1e4=np.mean(err>1e-4),fake=np.median(fake)))
    return pd.DataFrame(records)

def ratio(idx,z,offset,anchor=0):
    records=[]
    for num in ["PE","PS","PCF"]:
        x,y=z["PB"],z[num]
        a=(y[anchor]+offset[num])/(x[anchor]+offset["PB"])
        for day in range(anchor+2,250):
            mask=np.isfinite(a+x[day]+y[day]) & (a>0)
            design=np.column_stack([a*x[day],a,np.ones(len(a))])
            est=mask&(idx%2==0)
            b=fit(design[est],y[day,est])
            hold=mask&(idx%2==1)
            pred=design[hold]@b
            err=abs(pred-y[day,hold])
            fake=np.random.default_rng(85000+day).permutation(a[hold])
            ne=abs((b[0]*x[day,hold]+b[1])*fake+b[2]-y[day,hold])
            records.append(dict(name=num,day=day,n=hold.sum(),mult=b[0],pb=b[1]/b[0],other=-b[2],
                                mae=np.median(err),q90=np.quantile(err,.9),over1e4=np.mean(err>1e-4),
                                fake=np.median(ne),valid_zero=np.mean(x[day,hold]+b[1]/b[0]>0)))
    return pd.DataFrame(records)

def main():
    idx,z,r=data()
    raw=pd.read_parquet("Train.parquet",columns=KEY[:2]+list(COLS.values()))
    change={}
    for k,col in COLS.items():
        f=raw.pivot(index="date_enc",columns="Stk_enc",values=col)
        prior=f.shift(1)
        change[k]=(((f==0)!=(prior==0))&f.notna()&prior.notna()).sum(axis=1)
    pd.DataFrame(change).iloc[1:].to_csv(OUT/"zero_switch.csv")
    adj=adjacent(idx,z,r)
    offset=adj[adj.day==1].set_index("name").zero_prior
    pairs=ratio(idx,z,offset)
    # Post-hoc stability check only, never used in forecasts.
    late=ratio(idx,z,adj[adj.day==243].set_index("name").zero_prior,242)
    late.to_csv(OUT/"reanchor.csv",index=False)
    print("late",late.groupby("name").agg({"n":"sum","mae":"max","over1e4":"max","fake":"median"}))
    print("prior",pairs[pairs.day<242].groupby("name").agg({"n":"sum","mae":"max","over1e4":"max","fake":"median"}))
    for a,k in [(adj,"adjacent"),(pairs,"pairs")]:
        a.to_csv(OUT/(k+".csv"),index=False)
        print(k)
        print(a[a.day<242].groupby("name")[["mae","q90","over1e4","fake"]].median())
        print(a.loc[a.day==242].to_string(index=False))
        print(a.groupby("day").over1e4.mean().nlargest(14))

if __name__=="__main__":
    with threadpool_limits(1):
        main()
