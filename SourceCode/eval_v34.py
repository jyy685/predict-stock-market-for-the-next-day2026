"""价格剥离、风格配对与负对照对 V21 的增量。"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from calibrate_v34 import TRAIN, ROLL, OFFSETS, SEED, REPS
from model_v34 import XCOLS, CANDIDATES, fit_predict, matched_dates
from stock_v28 import historical
from eval_v28 import archived
from evaluation_v22 import pair_metrics, uniform, batch_auc, summarize, METRICS
from evaluate_v12 import sparse_four
from dispersion_v12 import bootstrap_counts
from market_evaluation import block_metrics, quadratic


def negative(key,y,d,base,reference,models,shift,shuffled):
    rows = []
    for tag in CANDIDATES:
        changes = np.vstack([shift[tag],shuffled[tag]])
        auc = batch_auc(base,d,y,changes)
        for name,v in auc.items():
            np.testing.assert_allclose(v[0],models["V21+"+tag][name],atol=1.e-11,rtol=0)
            for i,value in enumerate(v-reference[name]):
                rows.append(dict(period=key,model=tag,metric=name,draw=i,delta=value))
    return rows


def null_report(draws):
    mean = draws.groupby(["model","metric","draw"],sort=False).delta.mean().reset_index()
    complete = pd.concat([draws,mean.assign(period="rolling")],ignore_index=True)
    result = []
    for (key,tag,metric),g in complete.groupby(["period","model","metric"],sort=False):
        values = g.sort_values("draw").delta.to_numpy()
        observed,x = values[0],values[1:]
        if len(x)!=REPS:
            raise ValueError("Missing control draws")
        result.append(dict(period=key,model=tag,metric=metric,observed=observed,
                           wins=int((x<observed).sum()),ties=int((x==observed).sum()),
                           n=len(x),mean=x.mean(),lo=np.quantile(x,.025),hi=np.quantile(x,.975)))
    return pd.DataFrame(result),complete


def pair_diagnostics(key,tag,days,shift,base,old,wins,pairs):
    s,t = matched_dates(days)
    dist = abs(np.subtract.outer(np.arange(len(days)),np.arange(len(days))))
    mask = np.zeros_like(dist,bool)
    mask[s,t] = True
    mask[t,s] = True
    delta = wins-old
    level = days.rate.to_numpy()
    score = days["score_"+tag].to_numpy()
    series = days[tag].to_numpy()
    rows = []
    for name,ix in (("all",dist>0),("near",(dist>0)&(dist<12)),("long",dist>=12),
                    ("pairs",mask),("pairs_long",mask&(dist>=12))):
        i,j = np.where(np.triu(ix,k=1))
        n = len(i)
        row = dict(period=key,model=tag,scope=name,date_pairs=n,
                   contribution=delta[ix].sum()/pairs.sum(),
                   delta=delta[ix].sum()/pairs[ix].sum() if n else np.nan,
                   style_rho=spearmanr(series,level).statistic,
                   residual_rho=spearmanr(days["residual_"+tag],level).statistic,
                   V21_rho=spearmanr(days["residual_"+tag],base).statistic,
                   correction_rho=spearmanr(shift,level).statistic)
        for col,z in (("fixed",series),("pred",score),("V21",base),("changed",base+shift)):
            signs = np.sign((z[i]-z[j])*(level[i]-level[j]))
            row[col+"_hit"] = (.5+signs.mean()*.5) if n else np.nan
        rows.append(row)
    np.testing.assert_allclose(rows[1]["contribution"]+rows[2]["contribution"],
                               delta.sum()/pairs.sum(),atol=1.e-12,rtol=0)
    return rows


def assess(key,origin,start,block,target,outputs):
    pred,shift,detail,fit,shuffle = outputs
    y,d,base = [block[k] for k in ("label","date","base")]
    ids = d-start
    np.testing.assert_array_equal(np.bincount(ids,weights=y),target.positives)
    np.testing.assert_array_equal(np.bincount(ids),target.n)
    ref0,old,pairs,m,day_auc = block_metrics(y,d,base)
    reference = pair_metrics(old,pairs)
    if key in TRAIN:
        prior = archived(key)
        for field,source in [("pooled","auc"),("daily","daily_auc"),("sparse12","fixed12")]:
            np.testing.assert_allclose(reference[field],prior[source],atol=1.e-9,rtol=0)
            np.testing.assert_allclose(ref0[field],reference[field],atol=1.e-11,rtol=0)
    detail = detail.assign(period=key,market=m,rate=target.rate.to_numpy())
    n = len(target)
    drop = 1.-np.eye(n)
    loo_den = quadratic(drop,pairs)
    boot = bootstrap_counts(n,SEED+(list(TRAIN).index(key) if key in TRAIN else origin),reps=3000)
    boot_den = quadratic(boot,pairs)
    masks = sparse_four() if n==50 else None
    four_den = quadratic(masks,pairs) if masks is not None else None
    distant = abs(np.subtract.outer(np.arange(n),np.arange(n)))>=12
    long_den = quadratic(boot,pairs*distant)
    specs = [("V21","reference",None),("V21_mean","mean",m),("breadth","mean",target.breadth.to_numpy())]
    specs.extend((tag,"independent",v) for tag,v in pred.items())
    specs.extend(("V21+"+tag,"shift",v) for tag,v in shift.items())
    rows,sim,models,parts = [],{},{},[]
    for name,family,x in specs:
        if family=="reference":
            wins = old
        elif family=="shift":
            raw = base+x[ids]
            _,wins,den,means,ranking = block_metrics(y,d,raw)
            np.testing.assert_array_equal(den,pairs)
            np.testing.assert_allclose(ranking,day_auc,atol=1.e-12,rtol=0)
            np.testing.assert_allclose(means-m,x,atol=1.e-10,rtol=0)
            if max(abs(x))>.080000001:
                raise ValueError("Unbounded market shift")
            if name[4:] in CANDIDATES and key in TRAIN:
                parts.extend(pair_diagnostics(key,name[4:],detail,x,m,old,wins,pairs))
        else:
            wins = uniform(x,pairs)
            np.testing.assert_allclose(wins.sum()/pairs.sum(),roc_auc_score(y,x[ids]),atol=1.e-11,rtol=0)
        metrics = pair_metrics(wins,pairs)
        models[name] = metrics
        diff = wins-old
        loo = quadratic(drop,diff)/loo_den
        draws = quadratic(boot,diff)/boot_den
        gap = np.divide(quadratic(boot,diff*distant),long_den,
                        out=np.full(len(boot),np.nan),where=long_den>0)
        if key in (*ROLL,*OFFSETS):
            sim[key,name] = np.column_stack([draws,gap])
        four = quadratic(masks,diff)/four_den if masks is not None else None
        rows.append(dict(period=key,model=name,family=family,train_end=origin-2,first=start,last=int(d.max()),
                         **metrics,**{"delta_"+k:metrics[k]-reference[k] for k in METRICS},
                         four=four.mean() if four is not None else np.nan,
                         share4=(four>0).mean() if four is not None else np.nan,
                         loo_min=loo.min(),loo_max=loo.max(),boot_lo=np.quantile(draws,.025),
                         boot_hi=np.quantile(draws,.975),gap_lo=np.nanquantile(gap,.025),
                         gap_hi=np.nanquantile(gap,.975),gap_undefined=int((long_den==0).sum())))
    placebo = negative(key,y,d,base,reference,models,shift,shuffle) if key in ROLL else []
    return rows,detail,fit,sim,placebo,parts


def window(key,days,dates,labels,noise):
    if key not in TRAIN or days.index.max()>249 or dates.max()>249 or len(noise)!=250:
        raise ValueError("Train-only analysis")
    origin,start,end = TRAIN[key]
    history = days.loc[:origin-2]
    target = days.loc[start:end]
    samples = (noise[:origin-1],noise[start:end+1]) if key in ROLL else None
    outputs = fit_predict(history[XCOLS],target[XCOLS],history.rate,key,noise=samples)
    block = historical(key,dict(date=dates,label=labels))
    return assess(key,origin,start,block,target,outputs)


def aggregate(folds,sim,null):
    frame = summarize(folds,sim).drop(columns="train_screen")
    ctrl = null[null.period=="rolling"].set_index(["model","metric"])
    screen = []
    for _,row in frame.iterrows():
        tag = row.model.removeprefix("V21+")
        eligible = row.family=="shift" and tag in CANDIDATES
        n1 = ctrl.loc[(tag,"pooled"),"wins"] if eligible else np.nan
        n2 = ctrl.loc[(tag,"sparse12"),"wins"] if eligible else np.nan
        ok = (eligible and min(n1,n2)>=90 and min(row.n_wins,row.n_sparse,row.n_long)>=2
              and min(row.delta_pooled,row.delta_sparse12,row.delta_long12,row.four,
                      row.frozen_sparse,row.offset,row.offset_long)>0)
        screen.append(dict(eligible=eligible,placebo_wins=n1,sparse_placebo_wins=n2,train_screen=bool(ok)))
    return pd.concat([frame,pd.DataFrame(screen)],axis=1)


def evaluate(days,noise,dates,labels):
    blocks,traces,settings,sim,samples,parts = [],[],[],{},[],[]
    for key in TRAIN:
        rows,detail,fit,draws,placebo,pairs = window(key,days,dates,labels,noise)
        blocks.extend(rows)
        traces.append(detail)
        settings.append(fit)
        sim.update(draws)
        samples.extend(placebo)
        parts.extend(pairs)
        print("V34 Train window",key,"verified",flush=True)
    null,draws = null_report(pd.DataFrame(samples))
    folds = pd.DataFrame(blocks)
    summary = aggregate(folds,sim,null)
    return dict(folds=folds,summary=summary,placebo=null,placebo_draws=draws,
                shifts=pd.concat(traces,ignore_index=True),fit=pd.concat(settings,ignore_index=True),
                date_pairs=pd.DataFrame(parts))
