"""V71. Predict next-day breadth from the fraction of touches closing at the extreme."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from retrieval_v65 import metrics

OUT = Path("Results/V71")
SEED = 711216
BASE = ["breadth", "distance", "week", "width", "iqr"]
STRONG = [*BASE, "log_up", "log_down", "limit_diff"]
MAIN = ["100", "150", "200"]
SHIFT = ["75", "125", "175"]


def snapshot(day):
    assert "label" not in day and day.date_enc.nunique() == 1
    lags = day[[f"up_lag{k}" for k in range(5)]].to_numpy(float)
    breadth = (lags == 1).sum(0) / (lags >= 0).sum(0)
    day = day[day.v_missing == 0]
    ret, high, low, width = day[["v_ret","v_pullback","v_bounce","v_range"]].to_numpy(float).T
    ok = (abs(ret) < .149999) & (width < .299999)
    np.testing.assert_allclose(high[ok]+low[ok],width[ok],atol=5e-8)
    row = dict(breadth=breadth[0], distance=abs(breadth[0]-.5), week=breadth.mean(),
               width=np.median(width[ok]), iqr=np.ptp(np.quantile(ret[ok],[.25,.75])),
               limit_diff=day.v_close_limit.mean(), active=ok.sum(), excluded=(~ok).sum())
    for name,center,mask in [("main",.10,ok),("range",.10,ok & (width>1e-6)),("fake",.075,ok)]:
        rates = []
        for tag,extreme,gap in [("up",ret+high,high),("down",low-ret,low)]:
            touch = mask & (abs(extreme-center) <= .00200001)
            lock = touch & (gap<1e-6)
            row[name+"_touch_"+tag] = touch.sum()
            row[name+"_lock_"+tag] = lock.sum()
            rates.append((lock.sum()+5)/(touch.sum()+10))
        row[name] = rates[0]-rates[1]
    for tag in ["up","down"]:
        row["log_"+tag] = np.log1p(row["main_touch_"+tag])
    return row


def load():
    keys=["date_enc","Stk_enc","sample_id"]
    features=["v_ret","v_pullback","v_bounce","v_range","v_close_limit","v_missing"]
    raw=pd.read_parquet("Train.parquet",columns=keys+[f"up_lag{k}" for k in range(5)]+["label"])
    assert raw.sample_id.is_unique and raw.label.isin([0,1]).all()
    counts=raw.groupby("date_enc").label.agg(["size","sum","mean"])
    np.testing.assert_array_equal(counts.index,np.arange(250))
    price=pd.read_parquet("outputs/v14/Train_features.parquet",columns=keys+features)
    x=raw.drop(columns="label").merge(price,on=keys,validate="1:1")
    assert len(x)==len(raw)
    frame=pd.DataFrame([dict(date_enc=d,**snapshot(g)) for d,g in x.groupby("date_enc")]).set_index("date_enc")
    assert np.isfinite(frame.to_numpy()).all()
    frame.to_csv(OUT/"features.csv")
    return frame,counts


def forecast(frame,y,q,seed):
    n=len(y)
    assert n<=q[0]-1
    def fit(mat):
        m=mat[:n]
        z=(mat-m.mean(0))/m.std(0).clip(1e-10)
        x=z[:n]
        coef=np.linalg.solve(x.T@x+n*np.eye(z.shape[1]),x.T@(y-y.mean()))
        return y.mean()+z[q]@coef,coef[-1]

    pred={"raw":frame.main.to_numpy()[q]}
    coefs={}
    specs=dict(learned=["main"],baseline=BASE,baseline_main=[*BASE,"main"],strong=STRONG,
               plus=[*STRONG,"main"],nonflat=[*STRONG,"range"],placebo=[*STRONG,"fake"])
    for name,cols in specs.items():
        pred[name],coefs[name]=fit(frame[cols].to_numpy(float))
    controls=frame[STRONG].to_numpy(float)
    a=np.column_stack([np.ones(n),controls[:n]])
    s=frame.main.to_numpy()
    fitted=a@np.linalg.lstsq(a,s[:n],rcond=None)[0]
    resid=s[:n]-fitted
    blocks=np.split(np.arange(n),np.arange(5,n,5))
    rng=np.random.default_rng(seed)
    for i in range(99):
        order=np.concatenate([blocks[j] for j in rng.permutation(len(blocks))])
        fake=s.copy()
        fake[:n]=fitted+resid[order]
        pred["null"+str(i)],_=fit(np.column_stack([controls,fake]))
    return pred,coefs


def resample(pred,y,n,seed):
    rng=np.random.default_rng(seed)
    k=len(y)
    starts=rng.integers(k,size=(2000,k//5))
    idx=(starts[:,:,None]+np.arange(5))%k
    cnt=np.eye(k)[idx.reshape(-1,k)].sum(1)
    def bilinear(w):
        return ((cnt@w)*cnt).sum(1)
    w=np.outer(y,n-y)
    den=bilinear(w)
    def wins(score):
        return .5+.5*np.sign(np.subtract.outer(score,score))
    return bilinear(w*(wins(pred["plus"])-wins(pred["strong"])))/den


def run():
    x,c=load()
    rows,blocks,days=[],[],[]
    for j,tag in enumerate(MAIN+SHIFT+["frozen"]):
        first=int(tag) if tag!="frozen" else 150
        nfit=first-1 if tag!="frozen" else 99
        q=np.arange(first,first+(50 if tag!="frozen" else 100))
        pred,coefs=forecast(x,c["mean"].to_numpy()[:nfit],q,SEED+nfit)
        y,n=c["sum"].to_numpy()[q],c["size"].to_numpy()[q]
        if tag in MAIN:
            blocks.append(resample(pred,y,n,SEED+1000+j))
        out=pd.DataFrame(dict(period=tag,date_enc=q,fit_end=nfit-1))
        for name,s in pred.items():
            m=metrics(s,y,n)
            if not name.startswith("null"):
                out[name]=s
                chk=roc_auc_score(np.repeat([1,0],len(n)),np.tile(s,2),sample_weight=np.r_[y,n-y])
                np.testing.assert_allclose(m["auc"],chk,atol=1e-12,rtol=0)
            rows.append(dict(period=tag,model=name,coef_last=coefs.get(name,np.nan),**m))
        days.append(out)
    pd.concat(days).to_csv(OUT/"daily.csv",index=False)
    data=pd.DataFrame(rows)
    data.to_csv(OUT/"folds.csv",index=False)
    agg=data[data.period.isin(MAIN)].groupby("model")[["auc","far","fixed12"]].mean()
    agg["shift"]=data[data.period.isin(SHIFT)].groupby("model").auc.mean()
    agg["frozen"]=data[data.period=="frozen"].set_index("model").auc
    agg.to_csv(OUT/"summary.csv")
    matrix=data.pivot(index="period",columns="model",values="auc").loc[MAIN+SHIFT+["frozen"]]
    delta=matrix.plus-matrix.strong
    print(agg[~agg.index.str.startswith("null")].round(6))
    print(delta)
    print(x.filter(regex="main_touch|main_lock|fake_touch|fake_lock").describe().T)
    diff=agg.loc["plus"]-agg.loc["strong"]
    lo,hi=np.quantile(np.mean(blocks,axis=0),[.025,.975])
    beat=(agg.loc["plus","auc"]>agg[agg.index.str.startswith("null")].auc).sum()
    passed=(delta.loc[MAIN]>0).sum()>=2 and diff[["auc","far","shift","frozen"]].min()>0 and beat>=95 and agg.loc["plus","auc"]>agg.loc["placebo","auc"]
    result=dict(**diff.to_dict(),wins=(delta.loc[MAIN]>0).sum(),low=lo,high=hi,beats=beat,passed=passed)
    print(result)
    pd.DataFrame([result]).to_csv(OUT/"contrast.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()

