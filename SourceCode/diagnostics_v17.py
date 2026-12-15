"""B2 checks, matched trajectories, exact day-pair metrics and reference perturbations."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import dispersion_v12 as dm
import evaluate_v12 as v12
import market_evaluation as ev
from analogue_v17 import neighbours, nearest_rates, displacement
from features_v17 import VISIBLE, SEED, ROLL

KEYS = ["pooled", "daily", "cross", "sparse12"]


def binned(train, future):
    bounds = train.breadth.quantile([.2, .4, .6, .8]).to_numpy()
    groups = np.searchsorted(bounds, future.breadth)
    out = []
    ed = [0., *bounds, 1.]
    for i in range(5):
        g = future.iloc[np.where(groups == i)[0]]
        out.append(dict(bin=i+1, lower=ed[i], upper=ed[i+1], count=len(g), today=g.breadth.mean(),
                        next_day=g.rate.mean(), delta=(g.rate-g.breadth).mean(),
                        continuation=((g.breadth>.5)==(g.rate>.5)).mean(),
                        rising_count=int((g.pulse>0).sum()), fading_count=int((g.pulse<=0).sum())))
    return pd.DataFrame(out)


def matches(future):
    """Pair opposite paths at most five points apart today, without reusing a matched day."""
    b, p, d = [future[k].to_numpy() for k in ("breadth","pulse","rate")]
    gap = abs(b[:,None]-b[None,:])
    eligible = (p[:,None]>0) & (p[None,:]<0) & (gap <= .05)
    eligible &= abs(future.index.to_numpy()[:,None]-future.index.to_numpy()[None,:]) >= 6
    ia, ib = np.nonzero(eligible)
    used, out = set(), []
    for j in np.argsort(gap[ia,ib], kind="stable"):
        a, c = ia[j], ib[j]
        if a in used or c in used:
            continue
        used.update((a,c))
        out.append(dict(rising_date=int(future.index[a]), fading_date=int(future.index[c]),
                        rising_today=b[a], fading_today=b[c], rising_pulse=p[a], fading_pulse=p[c],
                        rising_tomorrow=d[a], fading_tomorrow=d[c], gap_next=d[a]-d[c],
                        gap_change=(d[a]-b[a])-(d[c]-b[c])))
    return pd.DataFrame(out)


def pressure(train, obs, origin, initial):
    """Post-hoc sensitivity checks specified in Results/V17/followup.md."""
    ref = train.loc[:min(origin-2, obs.index.min()-6)]
    y = ref.rate.to_numpy()
    signals, effects, curves = {}, {}, {}
    for k in (6,8,10,12):
        key = "today_k"+str(k)
        w = neighbours(ref[VISIBLE], obs, "today", k, np.random.default_rng(SEED))[0]
        pred = nearest_rates("today", w, None, None, y)[0]
        if k == 8:
            np.testing.assert_array_equal(pred, initial)
            effects["today_half"] = displacement(.5*(pred-y.mean()),0.)
            effects["today_double"] = displacement(2.*(pred-y.mean()),0.)
        else:
            signals[key] = pred
            effects[key] = displacement(pred,y.mean())
    def smooth(b):
        estimates = []
        for phase in range(6):
            sub = ref.iloc[phase::6]
            assert np.diff(sub.index).min() >= 6
            delta = b[:,None]-sub.breadth.to_numpy()[None,:]
            logits = -.5*(delta/.075)**2
            w = np.exp(logits-logits.max(axis=1, keepdims=True))
            w /= w.sum(1,keepdims=True)
            estimates.append(np.where((w*w).sum(1)<=.25, w @ sub.rate.to_numpy(), y.mean()))
        return np.mean(estimates,axis=0)
    signals["today_smooth"] = smooth(obs.breadth.to_numpy())
    effects["today_smooth"] = displacement(signals["today_smooth"],y.mean())
    # No future observations are used to construct this fixed artificial grid.
    grid = pd.DataFrame({"breadth":np.linspace(.01,.99,99)}, index=np.full(99,obs.index.min()))
    w = neighbours(ref[VISIBLE],grid,"today",8,np.random.default_rng(SEED))[0]
    curves = pd.DataFrame(dict(today=grid.breadth.to_numpy(),
                               knn=nearest_rates("today",w,None,None,y)[0],
                               smooth=smooth(grid.breadth.to_numpy()), library_mean=y.mean()))
    return signals, effects, curves


def day_pairs(future):
    p = future.positives.to_numpy(float)
    return np.outer(p, future.n.to_numpy()-p)


def market_wins(scores, pairs):
    x = np.asarray(scores)
    gap = x[..., :,None]-x[..., None,:]
    return ((gap > 0) + .5*(gap==0))*pairs


def sparse(pairs, wins, interval=12):
    idx = np.arange(len(pairs))
    values = []
    for phase in range(interval):
        sel = np.flatnonzero(idx%interval==phase)
        ask = np.ix_(sel, sel)
        values.append(wins[..., ask[0], ask[1]].sum(axis=(-2,-1)) / pairs[ask].sum())
    return np.mean(values,axis=0)


def null_test(pred, nulls, pairs, key, market):
    rows, archive = [], {}
    for (name, method), values in nulls.items():
        wins = market_wins(np.vstack([pred[name],values]), pairs)
        pool = wins.sum(axis=(-2,-1))/pairs.sum()
        np.testing.assert_allclose(pool[0],market[name]["pooled"], rtol=0, atol=1e-10)
        sm = sparse(pairs,wins)
        for metric, v in (("pooled",pool),("sparse12",sm)):
            rows.append(null_summary(key, name, method, metric, v))
            if method=="shuffle":
                archive[name,metric] = v
    return rows, archive


def null_summary(key, model, method, metric, values):
    actual, permuted = values[0], values[1:]
    wins = int((actual>permuted).sum())
    return dict(period=key, model=model, method=method, metric=metric, observed=actual, null_mean=permuted.mean(),
                null_q025=np.quantile(permuted,.025), null_q975=np.quantile(permuted,.975), wins=wins,
                draws=len(permuted), upper_tail=(len(permuted)+1-wins)/(len(permuted)+1))


def evaluator(future, base, dates, y, key):
    pairs = day_pairs(future)
    reference = ev.block_metrics(y, dates, base)
    ref, w0, d0, m0, dailies = reference
    np.testing.assert_array_equal(pairs, d0)
    if key.startswith("offset_"):
        old = pd.read_csv("Results/V13/folds.csv")
        saved = old[(old.period==key)&(old.model=="V12")].iloc[0]
        for item,metric in [("auc","pooled"),("daily","daily"),("fixed12","sparse12")]:
            np.testing.assert_allclose(saved[item], ref[metric], rtol=0.,atol=1e-9)
        seed = SEED + int(key.split("_")[-1])
    else:
        old = pd.read_csv("Results/V12/gate_folds.csv")
        saved = old[(old.period==key)&(old.model=="market")].iloc[0]
        for metric in KEYS:
            np.testing.assert_allclose(saved[metric], ref[metric], rtol=0.,atol=1e-9)
        seed = SEED + {"100":1, "150":2, "200":3, "frozen":4, "validation":5}[key]
    boot = dm.bootstrap_counts(len(future),seed)
    boo_den = ev.quadratic(boot, pairs)
    drop = 1.-np.eye(len(future))
    loo_den = ev.quadratic(drop, pairs)
    masks = v12.sparse_four() if len(future)==50 else None
    draws4 = ev.quadratic(masks, pairs) if masks is not None else None
    rates = future.rate.to_numpy()
    ids = dates-dates.min()
    def evaluate(name, family, values):
        if family=="reference":
            m, w, level = ref, w0, m0
        elif family=="standalone":
            w = market_wins(values,pairs)
            m = dict(pooled=w.sum()/pairs.sum(), daily=.5,
                     cross=(w.sum()-w.trace())/(pairs.sum()-pairs.trace()), sparse12=sparse(pairs,w))
            level = values
        else:
            raw = base + values[ids]
            m,w,_,level,daily = ev.block_metrics(y,dates,raw)
            np.testing.assert_allclose(level-m0, values, rtol=0, atol=1e-10)
            np.testing.assert_allclose(daily,dailies,rtol=0,atol=1e-12)
        diff = w-w0
        loo = ev.quadratic(drop, diff) / loo_den
        simulated = ev.quadratic(boot, diff) / boo_den
        four = ev.quadratic(masks,diff) / draws4 if masks is not None else None
        row = dict(period=key, model=name, family=family, **{k:m[k] for k in KEYS},
                   **{"delta_"+k:m[k]-ref[k] for k in KEYS},
                   spearman=spearmanr(rates,level).statistic if np.ptp(level)>1e-12 else np.nan,
                   loo_min=loo.min(), loo_max=loo.max(), low=np.quantile(simulated,.025),
                   high=np.quantile(simulated,.975), four=four.mean() if four is not None else np.nan,
                   share_four=(four>1e-12).mean() if four is not None else np.nan)
        return row, simulated
    return pairs, evaluate
