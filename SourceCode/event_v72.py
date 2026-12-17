"""V72. Fixed-effect event scores vs within-day-only reranking."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit, expit
from threadpoolctl import threadpool_limits
from review_v24 import TRAIN, PRIMARY, SHIFTS
from evaluate_v30 import aligned
from market_evaluation import block_metrics, paired_tests

OUT=Path("Results/V72")
KEY=["date_enc","Stk_enc","sample_id"]
LABELS=["up_lock","up_back","down_lock","down_back"]


def panel(split):
    assert split in ("Train","Validation")
    d=pd.read_parquet(split+".parquet",columns=KEY+["label"]).sort_values(KEY[:2]).reset_index(drop=True)
    v=pd.read_parquet("outputs/v14/"+split+"_features.parquet",
              columns=KEY+["v_missing","v_range","v_pullback","v_bounce","v_ret"])
    for k in KEY:
        np.testing.assert_array_equal(d[k],v[k])
    return d,v


def events(v,threshold):
    ok=(v.v_missing==0)&(v.v_range<.299999)&(v.v_ret.abs()<.149999)
    out=[]
    for sign,gap in [(1,v.v_pullback),(-1,v.v_bounce)]:
        touch=ok & ((sign*v.v_ret+gap-threshold).abs()<=.00200001)
        out.extend([touch&(gap<1e-6),touch&(gap>=1e-6)])
    return np.column_stack(out).astype(float)


def fit(d,x):
    s=x.sum(1)>0
    offset=logit(d.groupby("date_enc").label.transform("mean").to_numpy()[s])
    y=d.label.to_numpy()[s]
    a=x[s]
    def fun(c):
        z=offset+a@c
        return (np.logaddexp(0,z)-y*z).sum()+12.5*(c@c),a.T@(expit(z)-y)+25*c
    opt=minimize(fun,np.zeros(4),jac=True,method="L-BFGS-B",options={"ftol":1e-13})
    assert opt.success and abs(opt.jac).max()<.001
    return opt.x


def forecast(date,base,event,x,fake,fx):
    _,n=np.unique(date,return_counts=True)
    boundaries=np.r_[0,n.cumsum()]
    level=np.repeat(np.add.reduceat(base,boundaries[:-1])/n,n)
    main=np.where(x.any(1),level+event,base)
    control=np.where(fx.any(1),level+fake,base)
    rank=np.empty_like(base)
    for a,b in zip(boundaries,boundaries[1:]):
        # Preserve original V21 order for tied event scores.
        rank[a+np.lexsort((base[a:b],main[a:b]))]=np.sort(base[a:b])
    return dict(base=base,standalone=event,replace=main,rank=rank,control=control)


def experiment():
    train,v=panel("Train")
    xx=[events(v,k) for k in [.1,.075]]
    ref=pd.read_csv("Results/V71/features.csv",index_col=0)
    for j,k in enumerate(["up","down"]):
        q=pd.DataFrame(xx[0][:,2*j:2*j+2]).groupby(train.date_enc).sum()
        np.testing.assert_array_equal(q[0],ref["main_lock_"+k])
        np.testing.assert_array_equal(q.sum(1),ref["main_touch_"+k])
    params,rows,draws=[],[],[]
    def run(tag):
        if tag=="validation":
            origin,a,b=250,250,274
            keys,price=panel("Validation")
            with np.load("outputs/v21/validation.npz") as z:
                date,y,base=(z[k] for k in ("date","label","V21"))
            np.testing.assert_array_equal(date,keys.date_enc)
            np.testing.assert_array_equal(y,keys.label)
            baseline=pd.read_parquet("outputs/v10/baseline_250.parquet",columns=["date_enc","sample_id"],
                                     filters=[("date_enc","<=",274)])
            np.testing.assert_array_equal(baseline.sample_id,keys.sample_id)
            query=[events(price,k) for k in [.1,.075]]
        else:
            origin,a,b=TRAIN[tag]
            date,y,base=aligned(tag,origin,a,b,train)
            query=[w[train.date_enc.between(a,b)] for w in xx]
        m=train.date_enc<origin-1
        scores=[]
        for k,x,q in zip([.1,.075],xx,query):
            coef=fit(train[m],x[m])
            for j,name in enumerate(LABELS):
                params.append(dict(period=tag,threshold=k,name=name,fit_end=origin-2,coef=coef[j],
                                   train_n=x[m,j].sum(),count=q[:,j].sum()))
            scores.extend([q@coef,q])
        preds=forecast(date,base,*scores)
        far=abs(np.subtract.outer(np.unique(date),np.unique(date)))>=12
        table,wins={},{}
        for name,s in preds.items():
            stat,mat,pairs,_,_=block_metrics(y,date,s)
            wins[name]=mat
            table[name]={k:stat[k] for k in ["pooled","daily","cross","sparse12"]}
            table[name]["far"]=mat[far].sum()/pairs[far].sum()
        ci,sim=paired_tests(wins,pairs,origin)
        if tag in PRIMARY:
            draws.append(sim)
        for name,info in table.items():
            rows.append(dict(period=tag,name=name,**info,
                             **{"d_"+k:info[k]-table["base"][k] for k in info},
                             **{k:v for k,v in ci[name].items() if k!="ci95"},
                             low=ci[name]["ci95"][0],high=ci[name]["ci95"][1]))
    for tag in PRIMARY+SHIFTS+["frozen"]:
        run(tag)
    df=pd.DataFrame(rows)
    main=df[df.period.isin(PRIMARY)]
    s=main.groupby("name").mean(numeric_only=True).drop(columns=["loo_fraction","loo_min"])
    s["shift"]=df[df.period.isin(SHIFTS)].groupby("name").d_pooled.mean()
    s["frozen"]=df[df.period=="frozen"].set_index("name").d_pooled
    for name in s.index:
        s.loc[name,["low","high"]]=np.quantile(np.mean([z[name] for z in draws],axis=0),[.025,.975])
    print(s.round(6).to_string())
    s.to_csv(OUT/"summary.csv")
    print(main[main.name=="replace"].round(6).to_string(index=False))
    pd.DataFrame(rows).to_csv(OUT/"folds.csv",index=False)
    pd.DataFrame(params).to_csv(OUT/"coefficients.csv",index=False)
    if ((main[main.name=="replace"][["d_pooled","d_far"]]>0).all().all()
        and min(s.loc["replace",["shift","frozen"]])>0
        and s.loc["replace","d_pooled"]>s.loc["control","d_pooled"]):
        run("validation")
        print(pd.DataFrame(rows).tail(5).round(6).to_string(index=False))
        pd.DataFrame(rows).to_csv(OUT/"folds.csv",index=False)
        pd.DataFrame(params).to_csv(OUT/"coefficients.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        experiment()
