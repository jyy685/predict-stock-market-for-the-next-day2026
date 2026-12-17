"""V74 conditional random-pair residual. Exploratory, same dates as initial test."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import diffusion_v74 as d


def run():
    x=pd.read_csv(d.OUT/"features.csv",index_col=0)
    g=pd.read_csv(d.OUT/"shuffled.csv",index_col=0)
    t=pd.read_parquet("Train.parquet",columns=["label","date_enc"]).groupby("date_enc").label.agg(["mean","size","sum"])
    np.testing.assert_array_equal(x.index,t.index)
    np.testing.assert_array_equal(g.index,t.index)
    x["gap"]=x.expected-x.gap
    x=pd.concat([x,g.rsub(x.expected,axis=0)],axis=1)
    rows,days,boots=[],[],[]
    for tag in d.MAIN+d.SHIFTS+["frozen"]:
        a=int(tag) if tag!="frozen" else 100
        q=np.arange(a,a+50) if tag!="frozen" else np.arange(150,250)
        pred=d.fit(x,t,q,a-1)
        pred["expected"]=x.expected.loc[q].to_numpy()
        p,n=t.loc[q,"sum"].to_numpy(),t.loc[q,"size"].to_numpy()
        r=pred["gap"]
        loo=[]
        for i in range(len(q)):
            ix=np.arange(len(q))!=i
            loo.append(d.metrics(r[ix],p[ix],n[ix])["auc"])
        days.append(pd.DataFrame(dict(period=tag,date_enc=q,expected=pred["expected"],residual=r,
                                      learned=pred["plus"],actual=p/n,omitted=loo)))
        for k,y in pred.items():
            if k not in ["gap","plus","strong","expected"] and not k.startswith("null"):
                continue
            info=d.metrics(y,p,n)
            rows.append(dict(name=k,period=tag,**info))
        if tag in d.MAIN:
            starts=np.random.default_rng(d.SEED+a).integers(0,50,(2000,10))
            ix=((starts[:,:,None]+np.arange(5))%50).reshape(2000,50)
            sim=np.zeros((len(ix),50))
            np.add.at(sim,(np.arange(len(ix))[:,None],ix),1)
            boots.append(np.stack([d.bootstrap(pred[k],p,n,sim) for k in ["gap","strong","plus"]]))
            print(tag, "corr lag1/today/tomorrow",*[np.corrcoef(r,u)[0,1] for u in [x.loc[q,"yesterday"],x.loc[q,"B"],p/n]],"loo_min_max",min(loo),max(loo))
    pd.concat(days).to_csv(d.OUT/"follow_daily.csv",index=False)
    f=pd.DataFrame(rows)
    f.to_csv(d.OUT/"follow_folds.csv",index=False)
    main=f[f.period.isin(d.MAIN)]
    s=main.pivot(index="name",columns="period",values="auc").join(main.groupby("name").mean(numeric_only=True))
    s["shift"]=f[f.period.isin(d.SHIFTS)].groupby("name").auc.mean()
    s["frozen"]=f[f.period=="frozen"].set_index("name").auc
    s.to_csv(d.OUT/"follow_summary.csv")
    print(s[~s.index.str.startswith("null")].round(6).to_string())
    gap,strong,plus=np.mean(boots,axis=0)
    tables=[]
    for k,prefix,stat in [("gap","null",gap),("plus","nullplus",plus-strong)]:
        vals=s.loc[[prefix+str(i) for i in range(d.REPS)],"auc"]
        lo,hi=np.quantile(stat,[.025,.975])
        tables.append(dict(name=k,auc=s.loc[k,"auc"],mean_null=vals.mean(),beats=(vals<s.loc[k,"auc"]).sum(),low=lo,high=hi))
    print(pd.DataFrame(tables).to_string(index=False))
    pd.DataFrame(tables).to_csv(d.OUT/"follow_checks.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
