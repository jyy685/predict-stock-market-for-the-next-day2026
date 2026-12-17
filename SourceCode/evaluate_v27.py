"""V27 paired AUC reports for fixed, matched, and date-spaced controls."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

import dispersion_v12 as dm
import evaluate_v12 as review
import market_evaluation as ev
import ordinal_v27 as ordinal
import targets_v27 as tx


BASE = "V21"
MAIN = "ordinal20"
ROLLING = ["100","150","200"]
OFFSETS = [f"offset_{k}" for k in (75,125,175,225)]
METRICS = ["pooled","daily","cross","sparse12","sparse6","sparse9"]
FIXED = [BASE, MAIN, "band20", "binary20", "raw20", "equal20", "median20", "shuffle20",
         "independent", "replace"]
REGIMES = ("low","medium","high")


def history(diagnostics):
    # Validation contributes only its original contemporaneous binary label for evaluation.
    splits = ("Train","Validation") if diagnostics else ("Train",)
    frames = []
    for split in splits:
        truth = pd.read_parquet(f"{split}.parquet",columns=ordinal.KEYS + ["label"])
        truth = truth.sort_values(["date_enc","Stk_enc"]).reset_index(drop=True)
        ref = pd.read_parquet(f"outputs/v14/{split}_features.parquet",columns=ordinal.KEYS)
        for key in ordinal.KEYS:
            np.testing.assert_array_equal(truth[key],ref[key])
        frames.append(truth[["date_enc","label"]])
    return pd.concat(frames,ignore_index=True)


def archive(period, data, names=FIXED):
    origin,a,b = ordinal.WINDOWS[period]
    region = data.loc[data.date_enc.between(a,b)]
    with np.load(tx.CACHE/f"{period}.npz") as z:
        dates, market, stock = z["date"],z["market"],z["stock"]
        if int(z["source_end"])!=origin-2 or "label" in z or "ordinal" in z:
            raise ValueError("A forecast cache cannot contain outcomes")
        np.testing.assert_array_equal(region.date_enc,dates)
        predictions = {name:z[name] for name in names}
    with np.load(Path("outputs/v21")/f"{period}.npz") as ref:
        np.testing.assert_array_equal(dates,ref["date"])
        np.testing.assert_array_equal(predictions[BASE],ref[BASE])
        np.testing.assert_array_equal(region.label,ref["label"])
    y = region.label.to_numpy()
    return predictions,dates,y,market,stock


def paired(wins,den,counts,mask):
    boot = ev.quadratic(counts,wins)/ev.quadratic(counts,den)
    loo = 1.-np.eye(len(den))
    removed = ev.quadratic(loo,wins)/ev.quadratic(loo,den)
    lo,hi = np.quantile(boot,[.025,.975])
    summary = dict(delta=wins.sum()/den.sum(),lo95=lo,hi95=hi,
                   loo_min=removed.min(),loo_max=removed.max())
    if mask is not None:
        four = ev.quadratic(mask,wins)/ev.quadratic(mask,den)
        summary.update(four_delta=four.mean(),four_win=(four>1e-12).mean())
    return summary,boot


def slice_auc(dates, y, scores):
    """Overall and cross-date AUC, counting a one-class date in cross-date pairs only."""
    if not len(y) or y.min()==y.max():
        return dict(rows=len(y),dates=len(np.unique(dates)),usable=0,pooled=np.nan,
                    cross=np.nan,daily=np.nan)
    _,idx,n = np.unique(dates,return_inverse=True,return_counts=True)
    positives = np.bincount(idx,weights=y)
    within = positives*(n-positives)
    pairs = y.sum()*(len(y)-y.sum())
    total = roc_auc_score(y,scores)
    # Contiguous day slices and a stable average rank give exact half-credit on ties.
    from scipy.stats import rankdata
    wins = 0.
    auc = []
    bounds = np.r_[0,n.cumsum()]
    for k in np.flatnonzero(within>0):
        s = slice(bounds[k],bounds[k+1])
        rank = rankdata(scores[s])
        result = rank @ y[s] - positives[k]*(positives[k]+1.)/2.
        wins += result
        auc.append(result/within[k])
    cross = (total*pairs-wins)/(pairs-within.sum()) if pairs>within.sum() else np.nan
    return dict(rows=len(y),dates=len(n),usable=len(auc),pooled=total,cross=cross,
                daily=np.mean(auc) if auc else np.nan)


def volatility(period, predictions, dates, y, market, by_stock):
    rows = []
    for kind, values in [("date",market),("stock",by_stock)]:
        for j, tag in enumerate(REGIMES):
            choose = values==j
            d, target = dates[choose], y[choose]
            for name in (BASE,MAIN,"band20","binary20","shuffle20","raw20"):
                row = slice_auc(d,target,predictions[name][choose])
                if name==BASE:
                    prior = row
                diff = {"delta_"+k:row[k]-prior[k] for k in ("pooled","daily","cross")}
                rows.append(dict(period=period,axis=kind,band=tag,model=name,**row,**diff))
    return rows


def reconcile_v21(period, metrics):
    saved = pd.read_csv("Results/V21/folds.csv",dtype={"period":str})
    match = saved[(saved.period==period)&(saved.model==BASE)&(saved.reference=="V12")]
    if len(match)!=1:
        raise ValueError("Missing V21 reference")
    np.testing.assert_allclose([metrics[k] for k in ("pooled","daily","sparse12")],
                               match[["auc","daily_auc","fixed12"]].to_numpy()[0],
                               rtol=0.,atol=1e-10)


def evaluate(period, data):
    pred, dates, y, market, by_stock = archive(period,data)
    days,idx = np.unique(dates,return_inverse=True)
    masks = review.sparse_four() if len(days)==50 else None
    values, matrices, daily, detail = [], {}, {}, []
    for name, scores in pred.items():
        m,wins,den,level,auc = ev.block_metrics(y,dates,scores)
        sd = ordinal.stock.center(scores,idx)[2]
        if name==BASE:
            reconcile_v21(period,m)
            ref,loc,spread = m,level,sd
        if name=="independent":
            np.testing.assert_allclose(level,0.,atol=1e-10,rtol=0.)
            np.testing.assert_allclose(sd,1.,atol=1e-10,rtol=0.)
        else:
            np.testing.assert_allclose(level,loc,atol=1e-10,rtol=0.)
            np.testing.assert_allclose(sd,spread,atol=1e-10,rtol=0.)
        matrices[name],daily[name] = wins,auc
        extra = {}
        if masks is not None:
            extra["four"] = (ev.quadratic(masks,wins)/ev.quadratic(masks,den)).mean()
        values.append(dict(period=period,model=name,source_end=ordinal.WINDOWS[period][0]-2,
                           **{k:m[k] for k in METRICS},**{"delta_"+k:m[k]-ref[k] for k in METRICS},
                           min_daily=auc.min(),**extra))
    np.testing.assert_allclose(daily["replace"],daily["independent"],rtol=0.,atol=1e-11)
    counts = dm.bootstrap_counts(len(days),tx.SEED+list(ordinal.WINDOWS).index(period))
    tests,streams = [],{}
    for name,matrix in matrices.items():
        comparisons = [BASE] if name!=MAIN else [BASE,"binary20","shuffle20","raw20","band20"]
        for background in comparisons:
            delta = matrix-matrices[background]
            stats,boot = paired(delta,den,counts,masks)
            daygain = daily[name]-daily[background]
            dayboot = counts@daygain/len(daygain)
            dlo,dhi = np.quantile(dayboot,[.025,.975])
            tests.append(dict(period=period,model=name,reference=background,**stats,
                              day_mean=daygain.mean(),day_win=np.mean(daygain>1e-12),
                              daily_lo95=dlo,daily_hi95=dhi))
            streams[(name,background)] = (boot,dayboot)
    for i,d in enumerate(days):
        detail.append(dict(period=period,date_enc=d,**{k:v[i] for k,v in daily.items()}))
    conditions = volatility(period,pred,dates,y,market,by_stock)
    return values, detail, tests, streams, conditions


def aggregate(folds,streams,group):
    rows = folds[folds.period.isin(group)]
    by_model = rows.groupby("model",sort=False)
    summary = by_model[[*METRICS,"four"]].mean()
    for k in [*METRICS,"four"]:
        summary["delta_"+k] = summary[k]-summary.loc[BASE,k]
    for k in ["pooled","daily","sparse12","cross"]:
        summary[k+"_wins"] = by_model["delta_"+k].apply(lambda x:(x>1e-12).sum())
    intervals = []
    for key in streams[group[0]]:
        values = np.mean([streams[k][key] for k in group],axis=0)
        lo,hi = np.quantile(values,[.025,.975],axis=1)
        name,ref = key
        diff = summary.loc[name]-summary.loc[ref]
        intervals.append(dict(model=name,reference=ref,delta=diff.pooled,lo95=lo[0],hi95=hi[0],
                              daily=diff.daily,daily_lo95=lo[1],daily_hi95=hi[1],
                              sparse12=diff.sparse12,cross=diff.cross,four=diff.four))
    return summary.reset_index(),pd.DataFrame(intervals)


def sample_dates(n, length, reps=5000):
    rng = np.random.default_rng(tx.SEED+n)
    short = length-11*(n-1)
    draw = np.argpartition(rng.random((reps,short)),n-1,axis=1)[:,:n]
    selected = np.sort(draw,axis=1)+11*np.arange(n)
    if np.diff(selected,axis=1).min()<12 or selected.max()>=length:
        raise ValueError("Invalid sparse schedule")
    return selected


def wide(data, names=FIXED):
    pred,dates,y,_,_ = archive("early",data,names)
    n = np.bincount(dates-50)
    pos = np.bincount(dates-50,weights=y)
    den = np.outer(pos,n-pos)
    edges = np.r_[0,n.cumsum()]
    schedule = {k:sample_dates(k,length) for k,length in [(16,200),(18,225)]}
    summaries = {}
    for name,s in pred.items():
        wins = ev.compare_matrix(y,s,edges)
        summaries[name] = {}
        for k,draw in schedule.items():
            i,j = draw[:,:,None],draw[:,None,:]
            val = wins[i,j].sum((1,2))/den[i,j].sum((1,2))
            selected = np.isin(dates-50,draw[0])
            np.testing.assert_allclose(val[0],roc_auc_score(y[selected],s[selected]),atol=1e-12,rtol=0.)
            summaries[name][k] = val
    result = []
    for name,entries in summaries.items():
        for ref in ([BASE,"binary20","shuffle20"] if name==MAIN else [BASE]):
            for k,values in entries.items():
                delta = values-summaries[ref][k]
                low,high = np.quantile(delta,[.05,.95])
                result.append(dict(model=name,reference=ref,days=k,draws=len(values),
                                   source_end=48,auc=values.mean(),delta=delta.mean(),
                                   win=(delta>1e-12).mean(),q05=low,q95=high))
    return pd.DataFrame(result)


def report(diagnostics=False):
    data = history(diagnostics)
    tag = "diagnostic" if diagnostics else "main"
    windows = [*OFFSETS,"validation"] if diagnostics else [*ROLLING,"frozen"]
    group = OFFSETS if diagnostics else ROLLING
    rows, days, tests, streams, volatility_rows = [],[],[],{},[]
    for name in windows:
        fold, detail, pairs, boot, conditions = evaluate(name,data)
        rows.extend(fold)
        days.extend(detail)
        tests.extend(pairs)
        streams[name] = boot
        volatility_rows.extend(conditions)
        print(name, {v["model"]:float(round(v["delta_pooled"],7)) for v in fold
                     if v["model"] in [MAIN,"band20","raw20","binary20","shuffle20"]}, flush=True)
    folds = pd.DataFrame(rows)
    summary, bounds = aggregate(folds,streams,group)
    conditions = pd.DataFrame(volatility_rows)
    overall = conditions[conditions.period.isin(group)].groupby(["model","axis","band"],sort=False)
    volatility_summary = overall[["pooled","daily","cross","delta_pooled","delta_daily","delta_cross"]].mean()
    for name,df in [("folds",folds),("days",pd.DataFrame(days)),("paired",pd.DataFrame(tests)),
                    ("summary",summary),("ci",bounds),("volatility",conditions),
                    ("volatility_summary",volatility_summary.reset_index())]:
        tx.save(df,f"{tag}_{name}.csv")
    print(summary[["model","pooled","daily","sparse12","delta_pooled","delta_daily","delta_cross",
                   "delta_sparse12","delta_four"]].round(7).to_string(index=False),flush=True)
    if diagnostics:
        tx.save(wide(data),"wide.csv")
    paths = [Path(__file__),Path(ordinal.__file__),Path(tx.__file__),tx.OUT/"protocol.md",tx.OUT/"target_note.md"]
    dm.save_json(tx.RECORD,dict(uses_test=False,validation_labels_for_fit=False,diagnostics=diagnostics,
                                main=MAIN,fallback="band20",thresholds=tx.THRESHOLDS,blend=.20,
                                inputs=ordinal.INPUTS,settings=ordinal.SETTINGS,seed=tx.SEED,
                                windows=ordinal.WINDOWS,models=FIXED,
                                sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostics",action="store_true")
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with threadpool_limits(limits=2):
        report(parser.parse_args().diagnostics)
