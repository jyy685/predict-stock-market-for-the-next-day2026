"""Exact date-pair ROC contributions for the fixed V21 score and the V22 daily shifts."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from features_v22 import WINDOWS, ROLL, OFFSET, SEED, XCOLS, REPS
from model_v22 import fit_predict, null_turn
from dispersion_v12 import bootstrap_counts
from evaluate_v12 import sparse_four
from market_evaluation import block_metrics, quadratic

METRICS = ["pooled", "daily", "cross", "sparse12", "long12"]


def historical(key, dates, y):
    if key=="early":
        origin,start,end = 50,50,274
    else:
        origin,start,end = WINDOWS[key]
    if dates.max()<end:
        raise ValueError("Held-out data cannot enter training-stage reports")
    mask = (dates>=start)&(dates<=end)
    with np.load(f"outputs/v21/{key}.npz") as source:
        d,target,base = source["date"],source["label"],source["V21"]
    np.testing.assert_array_equal(d, dates[mask])
    np.testing.assert_array_equal(target, y[mask])
    return base,d,target


def pair_metrics(wins, pairs):
    total = pairs.sum()
    n = len(pairs)
    phase = np.arange(n)%12
    distant = abs(np.subtract.outer(np.arange(n),np.arange(n)))>=12
    values = []
    for i in range(12):
        subset = np.ix_(phase==i,phase==i)
        values.append(wins[subset].sum()/pairs[subset].sum())
    return dict(pooled=wins.sum()/total, daily=np.mean(wins.diagonal()/pairs.diagonal()),
                cross=(wins.sum()-wins.trace())/(total-pairs.trace()),
                sparse12=np.mean(values),long12=wins[distant].sum()/pairs[distant].sum())


def uniform(values,pairs):
    s = np.asarray(values)
    delta = s[:,None]-s[None,:]
    return pairs*((delta>0)+.5*(delta==0))


def quick_auc(y,scores):
    """AUC for several score vectors. Ranks at a tied score are averaged."""
    y = np.asarray(y,float)
    n = y.sum()
    ranks = rankdata(scores,method="average",axis=1)
    return (ranks@y-n*(n+1.)/2.)/(n*(len(y)-n))


def batch_auc(base,d,y,changes):
    ids = d-d.min()
    columns = np.flatnonzero(np.diff(ids,prepend=-1)>=1)
    if len(columns)!=changes.shape[1]:
        raise ValueError("Missing market shift")
    groups = [np.flatnonzero(ids%12==r) for r in range(12)]
    overall,sparse = [],[]
    for a in range(0,len(changes),8):
        raw = base[None,:]+changes[a:a+8,ids]
        overall.extend(quick_auc(y,raw))
        sparse.extend(np.mean([quick_auc(y[g],raw[:,g]) for g in groups],axis=0))
    return dict(pooled=np.asarray(overall),sparse12=np.asarray(sparse))


def placebo(key,history,obs,null,detail,base,d,y,reference,models):
    origin = WINDOWS[key][0]
    fake = null_turn(history,obs,origin,null,detail)
    draws = {}
    for name in ("late","turn","joint","agreement"):
        real = detail["change_"+name].to_numpy()
        shifted = np.array([np.roll(real,j) for j in range(1,len(obs))])
        comparison = [real[None,:],shifted]
        if name in fake:
            comparison.append(np.clip(.08*fake[name],-.08,.08))
        auc = batch_auc(base,d,y,np.vstack(comparison))
        for metric,x in auc.items():
            np.testing.assert_allclose(x[0],models["V21+"+name][metric],atol=1e-11,rtol=0)
            delta = x-reference[metric]
            draws[name,"circular",metric] = delta[:len(obs)]
            if name in fake:
                draws[name,"turn_shuffle",metric] = np.r_[delta[0],delta[len(obs):]]
    side = np.where(obs.breadth.to_numpy()>.5,1.,-1.)
    groups = np.vstack([detail.price_turn_same.to_numpy(),fake["agreement"]==side[None,:]])
    for field in ("continued","signed_next"):
        outcome = detail[field].to_numpy()
        left = (groups@outcome)/groups.sum(1)
        right = ((1.-groups)@outcome)/(1.-groups).sum(1)
        draws["group_gap","turn_shuffle",field] = left-right
    return draws


def window(key,days,dates,labels,null=None):
    origin,a,b = WINDOWS[key]
    history = days.loc[:origin-2]
    target = days.loc[a:b]
    obs = target[XCOLS]
    signals,changes,detail,fit = fit_predict(history,obs,origin)
    base,d,y = historical(key,dates,labels)
    ids = d-a
    ref0,old,pairs,m,day_auc = block_metrics(y,d,base)
    reference = pair_metrics(old,pairs)
    existing = pd.read_csv("Results/V21/folds.csv")
    saved = existing[(existing.period==key)&(existing.model=="V21")&(existing.reference=="V12")].iloc[0]
    for field,source in [("pooled","auc"),("daily","daily_auc"),("sparse12","fixed12")]:
        np.testing.assert_allclose(reference[field],saved[source],atol=1e-9,rtol=0)
        np.testing.assert_allclose(ref0[field],reference[field],atol=1e-11,rtol=0)
    np.testing.assert_array_equal(np.bincount(ids,weights=y),target.positives)
    np.testing.assert_array_equal(np.bincount(ids),target.n)
    if (pairs<=0).any():
        raise ValueError("Unexpected single-class date")
    n = len(obs)
    drop = 1.-np.eye(n)
    loo_den = quadratic(drop,pairs)
    boot = bootstrap_counts(n,SEED+list(WINDOWS).index(key),reps=3000)
    boot_den = quadratic(boot,pairs)
    masks = sparse_four() if n==50 else None
    distant = abs(np.subtract.outer(np.arange(n),np.arange(n)))>=12
    four_den = quadratic(masks,pairs) if masks is not None else None
    boot_gap_den = quadratic(boot,pairs*distant)
    detail["market"] = m
    detail["rate"] = target.rate.to_numpy()
    detail["continued"] = ((detail.rate>.5)==(detail.breadth>.5)).astype(int)
    detail["excess_hit"] = detail.continued-detail.q0
    detail["signed_next"] = (detail.rate-.5)*np.where(detail.breadth>.5,1.,-1.)
    detail["prior_brier"] = (detail.continued-detail.q0)**2
    detail["conditional_brier"] = (detail.continued-detail.q1)**2
    for col in ["low_recover","high_fade","up_giveback","down_repair","one_tick_share"]:
        detail[col] = target[col].to_numpy()
    # Independent market order, the V21 market component alone and fixed-stock shifts.
    to_check = [("V21","reference",None),("V21_mean","mean",m)]
    to_check.extend((tag,"independent",v) for tag,v in signals.items())
    to_check.extend(("V21+"+tag,"shift",v) for tag,v in changes.items())
    blocks, simulations, results = [], {}, {}
    for name,family,x in to_check:
        if family=="reference":
            wins = old
        elif family=="shift":
            raw = base+x[ids]
            _,wins,den,means,ranking = block_metrics(y,d,raw)
            np.testing.assert_array_equal(den,pairs)
            np.testing.assert_allclose(ranking,day_auc,atol=1e-12,rtol=0)
            np.testing.assert_allclose(means-m,x,atol=1e-10,rtol=0)
            if np.max(abs(x))>.08000001:
                raise ValueError("Unbounded daily correction")
        else:
            wins = uniform(x,pairs)
            np.testing.assert_allclose(wins.sum()/pairs.sum(),roc_auc_score(y,x[ids]),atol=1e-11,rtol=0)
        metrics = pair_metrics(wins,pairs)
        results[name] = metrics
        diff = wins-old
        loo = quadratic(drop,diff)/loo_den
        draws = quadratic(boot,diff)/boot_den
        gap_draws = np.divide(quadratic(boot,diff*distant),boot_gap_den,
                              out=np.full(len(boot),np.nan),where=boot_gap_den>0)
        if key in (*ROLL,*OFFSET):
            simulations[key,name] = np.column_stack([draws,gap_draws])
        four = quadratic(masks,diff)/four_den if masks is not None else None
        blocks.append(dict(period=key,model=name,family=family,train_end=origin-2,first=a,last=b,
                           **metrics,**{"delta_"+k:metrics[k]-reference[k] for k in METRICS},
                           four=four.mean() if four is not None else np.nan,
                           share4=(four>0).mean() if four is not None else np.nan,
                           loo_min=loo.min(),loo_max=loo.max(),
                           boot_lo=np.quantile(draws,.025),boot_hi=np.quantile(draws,.975),
                           gap_lo=np.nanquantile(gap_draws,.025),gap_hi=np.nanquantile(gap_draws,.975),
                           gap_undefined=int((boot_gap_den==0).sum())))
    negative = placebo(key,history,obs,null,detail,base,d,y,reference,results) if key in ROLL else {}
    return blocks,detail.assign(period=key),fit.assign(period=key),simulations,negative


def summarize(folds,sim):
    records = []
    for name,g in folds.groupby("model",sort=False):
        indexed = g.set_index("period")
        rr = indexed.loc[list(ROLL)]
        off = indexed.loc[list(OFFSET)]
        frozen = indexed.loc["frozen"]
        row = dict(model=name,family=g.family.iloc[0],
                   **{k:rr[k].mean() for k in METRICS},
                   **{"delta_"+k:rr["delta_"+k].mean() for k in METRICS},
                   n_wins=int((rr.delta_pooled>0).sum()), n_sparse=int((rr.delta_sparse12>0).sum()),
                   n_long=int((rr.delta_long12>0).sum()),four=rr.four.mean(),share4=rr.share4.mean(),
                   worst=rr.delta_pooled.min(),worst_sparse=rr.delta_sparse12.min(),
                   min_loo=rr.delta_pooled.mean()+(rr.loo_min-rr.delta_pooled).min()/3,
                   max_loo=rr.delta_pooled.mean()+(rr.loo_max-rr.delta_pooled).max()/3,
                   frozen=frozen.delta_pooled,frozen_sparse=frozen.delta_sparse12,
                   frozen_long=frozen.delta_long12,offset=off.delta_pooled.mean(),
                   offset_sparse=off.delta_sparse12.mean(),offset_long=off.delta_long12.mean())
        for prefix,keys in (("rolling",ROLL),("offset",OFFSET)):
            overall,gap = np.mean([sim[key,name] for key in keys],axis=0).T
            for metric,x in (("pooled",overall),("long12",gap)):
                lo,hi = np.nanquantile(x,[.025,.975])
                row[prefix+"_"+metric+"_lo"] = lo
                row[prefix+"_"+metric+"_hi"] = hi
        row["train_screen"] = bool(min(row[k] for k in ("delta_pooled","delta_sparse12","delta_long12",
                                    "four","frozen_sparse","offset","offset_long"))>0
                                   and min(row["n_wins"],row["n_sparse"])>=2)
        records.append(row)
    return pd.DataFrame(records)


def null_summary(samples):
    rows = []
    for name,method,metric in samples["100"]:
        collected = {k:samples[k][name,method,metric] for k in ROLL}
        # Identical shifts in each 50-day block. Shuffle draws use independent daily permutations.
        collected["rolling"] = np.mean(list(collected.values()),axis=0)
        for key,values in collected.items():
            actual,control = values[0],values[1:]
            if method=="turn_shuffle":
                assert len(control)==REPS
            rows.append(dict(period=key,model=name,test=method,metric=metric,observed=actual,
                             n=len(control),wins=int((actual>control).sum()),mean=control.mean(),
                             low=np.quantile(control,.025),high=np.quantile(control,.975)))
    return pd.DataFrame(rows)
