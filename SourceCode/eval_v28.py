"""跨日股票对 AUC、时序对照和 V28 训练期预设判断。"""
import io

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from dispersion_v12 import bootstrap_counts
from evaluate_v12 import sparse_four
from evaluation_v22 import pair_metrics, uniform, batch_auc, summarize, METRICS
from market_evaluation import block_metrics, quadratic

from events_v28 import TRAIN, ROLL, OFFSETS, SEED
from model_v28 import VISIBLE, fit_predict
from stock_v28 import historical, stock_variant
from diagnose_v28 import pair_split, partitions, state_links


def archived(key):
    if key not in TRAIN:
        raise ValueError("Only historical training references are allowed")
    # Select just the reported V21 row for the requested historical period.
    with open("Results/V21/folds.csv",encoding="utf-8-sig") as f:
        header = next(f)
        lines = [line for line in f if line.startswith(key+",V21,")]
    rows = pd.read_csv(io.StringIO(header+"".join(lines)))
    return rows[rows.reference=="V12"].iloc[0]


def null_draws(key,base,d,y,signal,reference,real):
    rng = np.random.default_rng(SEED+500+ROLL.index(key))
    signs = np.repeat(rng.choice([-1,1],size=(100,(len(signal)+4)//5)),5,axis=1)[:,:len(signal)]
    changes = np.vstack([signal,signs*signal])
    np.testing.assert_allclose(abs(changes),np.broadcast_to(abs(signal),changes.shape),atol=0,rtol=0)
    auc = batch_auc(base,d,y,changes)
    diff = {}
    for name,x in auc.items():
        np.testing.assert_allclose(x[0],real[name],atol=1.e-11,rtol=0)
        diff[name] = x-reference[name]
    return diff


def null_report(samples):
    rows,details = [],[]
    for metric in ("pooled","sparse12"):
        collected = {k:samples[k][metric] for k in ROLL}
        collected["rolling"] = np.mean(list(collected.values()),axis=0)
        for key,values in collected.items():
            actual,control = values[0],values[1:]
            if len(control)!=100:
                raise AssertionError("Missing null runs")
            rows.append(dict(period=key,metric=metric,observed=actual,n=len(control),
                             wins=int((actual>control).sum()),ties=int((control==actual).sum()),
                             mean=control.mean(),low=np.quantile(control,.025),
                             high=np.quantile(control,.975)))
            details.extend(dict(period=key,metric=metric,draw=j,delta=x) for j,x in enumerate(values))
    return pd.DataFrame(rows),pd.DataFrame(details)


def window(key,days,panel,stock=False):
    if key not in TRAIN or days.index.max()>249 or panel["date"].max()>249:
        raise ValueError("Invalid evaluation scope")
    origin,a,b = TRAIN[key]
    train = days.loc[:origin-2,VISIBLE]
    target = days.loc[a:b]
    scores,shifts,detail,fit = fit_predict(train,target[VISIBLE],key)
    stocks = historical(key,panel)
    base,d,y = [stocks[k] for k in ("base","date","label")]
    ids = d-a
    ref0,old,pairs,m,day_auc = block_metrics(y,d,base)
    reference = pair_metrics(old,pairs)
    prev = archived(key)
    for field,source in [("pooled","auc"),("daily","daily_auc"),("sparse12","fixed12")]:
        np.testing.assert_allclose(reference[field],prev[source],atol=1.e-9,rtol=0)
        np.testing.assert_allclose(ref0[field],reference[field],atol=1.e-11,rtol=0)
    np.testing.assert_array_equal(np.bincount(ids,weights=y),target.positives)
    np.testing.assert_array_equal(np.bincount(ids),target.n)
    detail["period"] = key
    detail["market"] = m
    detail["rate"] = target.rate.to_numpy()
    n = len(target)
    drop = 1.-np.eye(n)
    loo_den = quadratic(drop,pairs)
    boot = bootstrap_counts(n,SEED+list(TRAIN).index(key),reps=3000)
    boot_den = quadratic(boot,pairs)
    masks = sparse_four() if n==50 else None
    four_den = quadratic(masks,pairs) if masks is not None else None
    distant = abs(np.subtract.outer(np.arange(n),np.arange(n)))>=12
    gap_den = quadratic(boot,pairs*distant)
    specs = [("V21","reference",None),("V21_mean","mean",m),("breadth","mean",detail.breadth.to_numpy())]
    specs += [(tag,"independent",x) for tag,x in scores.items()]
    specs += [("V21+"+tag,"shift",x) for tag,x in shifts.items()]
    if stock:
        specs.append(("V21+stock","stock",stock_variant(base,d,stocks["case"])))
    rows,sim,models = [],{},{}
    for name,family,x in specs:
        if family=="reference":
            wins = old
        elif family in ("shift","stock"):
            raw = base+x[ids] if family=="shift" else x
            _,wins,den,means,ranking = block_metrics(y,d,raw)
            np.testing.assert_array_equal(den,pairs)
            if family=="shift":
                np.testing.assert_allclose(ranking,day_auc,atol=1.e-12,rtol=0)
                np.testing.assert_allclose(means-m,x,atol=1.e-10,rtol=0)
            else:
                np.testing.assert_allclose(means,m,atol=1.e-10,rtol=0)
        else:
            wins = uniform(x,pairs)
            np.testing.assert_allclose(wins.sum()/pairs.sum(),roc_auc_score(y,x[ids]),atol=1.e-11,rtol=0)
        if name=="V21+retention":
            split = pair_split(key,detail,old,wins,pairs)
        metrics = pair_metrics(wins,pairs)
        models[name] = metrics
        diff = wins-old
        loo = quadratic(drop,diff)/loo_den
        draws = quadratic(boot,diff)/boot_den
        gaps = np.divide(quadratic(boot,diff*distant),gap_den,
                         out=np.full(len(boot),np.nan),where=gap_den>0)
        if key in (*ROLL,*OFFSETS):
            sim[key,name] = np.column_stack([draws,gaps])
        four = quadratic(masks,diff)/four_den if masks is not None else None
        rows.append(dict(period=key,model=name,family=family,train_end=origin-2,first=a,last=b,
                         **metrics,**{"delta_"+k:metrics[k]-reference[k] for k in METRICS},
                         four=four.mean() if four is not None else np.nan,
                         share4=(four>0).mean() if four is not None else np.nan,
                         loo_min=loo.min(),loo_max=loo.max(),
                         dropped_min=a+int(np.argmin(loo)),dropped_max=a+int(np.argmax(loo)),
                         boot_lo=np.quantile(draws,.025),boot_hi=np.quantile(draws,.975),
                         gap_lo=np.nanquantile(gaps,.025),gap_hi=np.nanquantile(gaps,.975),
                         gap_undefined=int((gap_den==0).sum())))
    placebo = null_draws(key,base,d,y,shifts["retention"],reference,models["V21+retention"]) if key in ROLL else {}
    return rows,detail,fit,sim,placebo,split


def aggregate(folds,sim):
    summary = summarize(folds,sim).drop(columns="train_screen")
    decisions = []
    for _,x in summary.iterrows():
        g = folds[folds.model==x.model].set_index("period")
        r = g.loc[list(ROLL)]
        o = g.loc[list(OFFSETS)]
        n_daily = int((r.delta_daily>0).sum())
        eligible = x.family=="shift" and x.model!="V21+pseudo08"
        market = (eligible and x.n_wins>=2 and x.n_sparse>=2 and x.n_long>=2
                  and min(x.delta_pooled,x.delta_sparse12,x.delta_long12,x.four,
                          x.frozen_sparse,x.offset,x.offset_long)>0)
        stock = (x.family=="stock" and n_daily==3 and min(x.n_wins,x.n_sparse)>=2
                 and min(x.delta_pooled,x.delta_sparse12,g.loc["frozen","delta_daily"],
                         o.delta_daily.mean())>0)
        decisions.append(dict(n_daily=n_daily,frozen_daily=g.loc["frozen","delta_daily"],
                              offset_daily=o.delta_daily.mean(),eligible=eligible or x.family=="stock",
                              train_screen=bool(market or stock)))
    return pd.concat([summary,pd.DataFrame(decisions)],axis=1)


def train_evaluation(days,panel,stock):
    folds,traces,priors,sim,samples,parts = [],[],[],{},{},[]
    for key in TRAIN:
        rows,trace,fit,draws,placebo,split = window(key,days,panel,stock)
        parts.extend(split)
        folds.extend(rows)
        traces.append(trace)
        priors.append(fit)
        sim.update(draws)
        samples[key] = placebo
        print("V28 train-only",key,"checked",flush=True)
    table = pd.DataFrame(folds)
    summary = aggregate(table,sim)
    null,all_draws = null_report(samples)
    shifts = pd.concat(traces,ignore_index=True)
    return dict(folds=table,summary=summary,shifts=shifts,
                partitions=partitions(pd.DataFrame(parts)),links=state_links(shifts),
                priors=pd.concat(priors,ignore_index=True),placebo=null,placebo_draws=all_draws)
