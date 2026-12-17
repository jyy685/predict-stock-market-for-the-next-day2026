"""V64. Recover V40's unfinished precursor as an independent day-ranking model."""
from dataclasses import replace
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import relay_v40 as old

ROOT=Path("Results/V64")
ROUNDS=32
FIELDS=["relay"]+[f"random_{i:02}" for i in range(1,ROUNDS+1)]
EXTRA=["today","history","realized","expected"]
SIGNALS=FIELDS+EXTRA
X=["breadth","mean5","distance","persistence"]
PRIMARY=["100","150","200"]
OFFSETS=["75","125","175"]
SEED=2026121664

def save(rows,name):
    pd.DataFrame(rows).to_csv(ROOT/(name+".csv"),index=False,float_format="%.13g")

def controls(df):
    rows=[]
    for day,g in df.groupby("date_enc"):
        a=g[old.FLAGS].to_numpy().T
        b=(a==1).sum(1)/(a>=0).sum(1)
        change=[]
        for now,prev in zip(a[:-1],a[1:]):
            change.append(now[(now>=0)&(prev==1)].mean()-now[(now>=0)&(prev==0)].mean())
        rows.append([day,b[0],b.mean(),abs(b[0]-.5),np.mean(change)])
    return pd.DataFrame(rows,columns=["date_enc",*X]).set_index("date_enc")

def features(prof,obs):
    q=old.summarize(prof,obs)
    # Zero fitted offsets and slopes to recover the realized part of the vote.
    zero=np.zeros_like(prof.mean)
    raw=old.summarize(replace(prof,mean=zero,beta=zero,weight=prof.weight[:,:1]),obs)
    q["realized"]=raw.relay
    q["expected"]=q.realized-q.relay
    np.testing.assert_allclose(q.today-q.history,q.relay)
    assert np.isfinite(q.to_numpy()).all()
    assert (q.index-q.profile_end>=2).all()
    return q

def second(train,query,y,signals=SIGNALS):
    assert max(train.index)<=min(query.index)-2 and train.index.equals(y.index)
    assert set(query)==set(train) and 'label' not in query
    ctr=train[X].to_numpy()
    mu=ctr.mean(0)
    sd=ctr.std(0).clip(1e-9)
    x=(ctr-mu)/sd
    q=(query[X].to_numpy()-mu)/sd
    yc=y.to_numpy()-y.mean()
    baseline=y.mean()+q@np.linalg.solve(x.T@x+50*np.eye(x.shape[1]),x.T@yc)
    raw,future=train[signals].to_numpy(),query[signals].to_numpy()
    r=raw-raw.mean(0)
    u=future-raw.mean(0)
    def ridge(a,b):
        scale=a.std(0).clip(1e-9)
        z=a/scale
        coef=z.T@yc/((z*z).sum(0)+50)
        return coef,b/scale*coef
    proj=np.linalg.lstsq(x,r,rcond=None)[0]
    slope,single=ridge(r,u)
    coef,delta=ridge(r-x@proj,u-q@proj)
    outputs={"breadth_controls":baseline.clip(.001,.999)}
    for j,name in enumerate(signals):
        outputs["raw_"+name]=future[:,j]
        outputs["learn_"+name]=(y.mean()+single[:,j]).clip(.001,.999)
        outputs["plus_"+name]=(baseline+delta[:,j]).clip(.001,.999)
    return outputs,pd.DataFrame(dict(signal=signals,raw_slope=slope,partial_slope=coef))

def quad(m,w):
    return ((m@w)*m).sum(1)

def masks(n):
    group=np.eye(12)[np.arange(n)%12].T
    far=np.abs(np.subtract.outer(np.arange(n),np.arange(n)))>=12
    four=None
    if n==50:
        ix=np.array(list(combinations(range(17),4)))+11*np.arange(4)
        assert len(ix)==2380 and np.diff(ix,axis=1).min()==12
        four=np.zeros((len(ix),n))
        four[np.arange(len(ix))[:,None],ix]=1.
    return group,far,four

def counts(values,den):
    return den*((values[:,None]>values[None,:]).astype(float)+.5*(values[:,None]==values[None,:]))

def run():
    panel=pd.read_parquet("Train.parquet",columns=old.OBS+["feature012","label"])
    assert not panel.duplicated(old.KEYS).any()
    assert panel.label.isin([0,1]).all()
    obs=panel[old.OBS]
    day=controls(obs)
    labels=panel.groupby("date_enc").label.agg(["mean","size","sum"])
    np.testing.assert_array_equal(day.index,np.arange(250))
    profiles,history={},[]
    for start in range(25,250,25):
        past=panel.loc[panel.date_enc<=start-2,old.HISTORY]
        profile=old.fit(past,start)
        assert profile.stop==start-2
        profiles[start]=profile
        for group in range(5):
            weights=profile.weight[profile.group==group]
            np.testing.assert_allclose(np.sort(weights,axis=0),np.tile(np.sort(weights[:,0])[:,None],(1,33)))
        z=features(profile,obs[obs.date_enc.between(start,start+24)])
        history.append(z)
    train_view=pd.concat(history).join(day)
    save(train_view.reset_index(),"history")
    results,series,coeffs,boot=[],[],[],[]
    rng=np.random.default_rng(SEED)
    for tag in PRIMARY+OFFSETS+["frozen"]:
        origin,start,end=(100,150,249) if tag=="frozen" else (int(tag),int(tag),int(tag)+49)
        tr=train_view.loc[25:origin-2]
        visible=obs[obs.date_enc.between(start,end)]
        prof=profiles[origin]
        query=features(prof,visible).join(day)
        # Missing or future samples elsewhere cannot change the first snapshot.
        one=features(prof,visible[visible.date_enc==start]).join(day)
        np.testing.assert_allclose(one.to_numpy(),query.iloc[:1].to_numpy(),atol=1e-12)
        preds,co=second(tr,query,labels.loc[tr.index,"mean"])
        first,_=second(tr,one,labels.loc[tr.index,"mean"])
        for name in preds:
            np.testing.assert_allclose(first[name],preds[name][:1],atol=1e-11)
        coeffs.append(co.assign(period=tag,fit_end=origin-2))
        actual=labels.loc[query.index]
        positive=actual["sum"].to_numpy(float)
        negative=actual["size"].to_numpy()-positive
        y=actual["mean"].to_numpy()
        den=np.outer(positive,negative)
        n=len(y)
        phase,far,four=masks(n)
        phase_den=quad(phase,den)
        four_den=quad(four,den) if four is not None else None
        selected={k:v for k,v in preds.items() if "random" not in k}
        series.append(query[[*X,"profile_end","count"]].assign(period=tag,actual=y,**selected).reset_index())
        for name,s in preds.items():
            w=counts(s,den)
            pooled=w.sum()/den.sum()
            if name in selected:
                check=roc_auc_score(np.r_[np.ones(n),np.zeros(n)],np.tile(s,2),sample_weight=np.r_[positive,negative])
                np.testing.assert_allclose(check,pooled,atol=1e-11)
            results.append(dict(period=tag,model=name,pooled=pooled,far=w[far].sum()/den[far].sum(),
                     sparse12=(quad(phase,w)/phase_den).mean(),
                     four=(quad(four,w)/four_den).mean() if four is not None else np.nan,
                     rho=spearmanr(y,s).statistic,mse=np.nan if name.startswith('raw') else np.square(y-s).mean(),
                     hit=np.mean((s>(0 if name.startswith('raw') else .5))==(y>.5))))
        if tag in PRIMARY:
            for width in [5,10]:
                ix=(rng.integers(n,size=(2000,n//width,1))+np.arange(width))%n
                m=np.zeros((len(ix),n))
                np.add.at(m,(np.arange(len(ix))[:,None],ix.reshape(len(ix),n)),1.)
                w0=quad(m,den)
                base=quad(m,counts(preds["breadth_controls"],den))/w0
                for name,s in selected.items():
                    score=quad(m,counts(s,den))/w0
                    gain=score-(base if name.startswith("plus") else .5)
                    boot.append(pd.DataFrame(dict(period=tag,model=name,block=width,rep=np.arange(len(ix)),gain=gain)))
        print(tag,flush=True)
    f=pd.DataFrame(results)
    save(f,"folds")
    save(pd.concat(coeffs),"fits")
    save(pd.concat(series),"predictions")
    mid=f[f.period.isin(PRIMARY)]
    keep=["pooled","far","sparse12","four","rho","mse","hit"]
    t=mid.groupby("model")[keep].mean()
    t["shift"]=f[f.period.isin(OFFSETS)].groupby("model").pooled.mean()
    t["frozen"]=f[f.period=="frozen"].set_index("model").pooled
    for metric in ["pooled","far","sparse12","four","shift","frozen"]:
        t["delta_"+metric]=t[metric]-np.where(t.index.str.startswith("plus"),t.loc["breadth_controls",metric],.5)
    wide=mid.pivot(index="model",columns="period",values="pooled")
    t["wins"]=((wide.to_numpy()>np.where(wide.index.str.startswith("plus")[:,None],wide.loc["breadth_controls"].to_numpy(),.5))).sum(1)
    for typ in ["raw","learn","plus"]:
        cmp=t.loc[t.index.str.startswith(typ+"_random"),"pooled"]
        assert len(cmp)==ROUNDS
        t.loc[typ+"_relay","beats"]=(t.loc[typ+"_relay","pooled"]>cmp).sum()
    intervals=pd.concat(boot).groupby(["model","block","rep"]).gain.mean().groupby(level=[0,1]).quantile([.025,.975]).unstack()
    intervals.columns=["low","high"]
    save(intervals.reset_index(),"intervals")
    save(t.reset_index(),"summary")
    print(t[~t.index.str.contains("random")].round(5).to_string())
    print(intervals.loc[["raw_relay","plus_relay","learn_relay"]])

if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()

