"""Paired, strictly Train-only evaluation of the predeclared volatility partition."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import evaluate_v27 as check
import volatility_v33 as v
from audit_v27 import orthogonal

BASE, MAIN = v.BASE, v.MAIN
FAKE = "placebo_mean"
CENTRAL = ["pooled","daily","sparse12"]
GROUPS = dict(rolling=v.ROLLING, offsets=v.OFFSETS, frozen=["frozen"])
REFERENCES = [BASE,"global20","scaled20",FAKE]
RIVAL = ["global20","scaled20","binary20","ordinal20","hurdle"]


def read(period):
    if period not in v.WINDOWS or v.WINDOWS[period][2]>249:
        raise ValueError("Historical training windows only")
    start,first,last = v.WINDOWS[period]
    with np.load(v.CACHE / f"{period}.npz") as z:
        if z["stop"].item()!=start-2 or "label" in z:
            raise ValueError("Unexpected metadata or label in a prediction cache")
        pred = {name:z[name] for name in v.NAMES}
        dates, iq, bins = z["date"],z["iqr"],z["bin_id"]
    np.testing.assert_array_equal(np.unique(dates),np.arange(first,last+1))
    if bins.shape!=iq.shape or len(iq)!=last-first+1 or set(bins)!={0,1,2}:
        raise ValueError("Dispersion group missing")
    meta = pd.read_csv(v.OUT/"windows.csv",dtype={"period":str}).set_index("period").loc[period]
    if meta.stop!=start-2 or not np.isfinite(iq).all() or iq.min()<0.:
        raise ValueError("Invalid training boundary or spread")
    # CSV values are rounded for display, so skip exact ties when checking the cutoffs again.
    limits = np.array([meta.low,meta.high])
    clear = np.abs(iq[:,None]-limits[None,:]).min(axis=1)>1e-9
    np.testing.assert_array_equal(bins[clear],np.searchsorted(limits,iq[clear],side="left"))
    np.testing.assert_array_equal(np.bincount(bins),[meta["score_"+k] for k in v.BANDS])
    peers = {k:pred[k] for k in RIVAL[:2]}
    for version, columns in [(21,[]),(27,["binary20","ordinal20"]),(29,["hurdle"])]:
        with np.load(Path(f"outputs/v{version}")/f"{period}.npz") as z:
            np.testing.assert_array_equal(dates,z["date"])
            np.testing.assert_array_equal(pred[BASE],z[BASE])
            if version==21:
                y = z["label"]
            if version==29:
                np.testing.assert_array_equal(z["label"],y)
            peers.update({k:z[k] for k in columns})
    return dates, y, pred, peers, iq, bins


def similarity(stock,base,peers):
    """Fraction of the daily blended score unexplained by V21 and a scaled global model."""
    z = (stock-stock.mean())/stock.std()
    x = (base-base.mean())/base.std()
    diff = z-x*np.mean(z*x)
    unit = orthogonal(stock,base)
    scaled = orthogonal(peers["scaled20"],base)
    extra = diff-scaled*np.mean(diff*scaled)
    values = {f"corr_{k}":np.mean(unit*orthogonal(p,base)) for k,p in peers.items()}
    return dict(**values,beyond_V21_sd=diff.std(),beyond_scaled_sd=extra.std(),
                extra_fraction=extra.std()/max(diff.std(),1e-12))


def conditional(wins,den,band):
    area = np.ix_(band,band)
    if not np.any(band):
        raise ValueError("Cannot score a missing partition")
    w, d = wins[area],den[area]
    cross = d.sum()-d.trace()
    return dict(pooled=w.sum()/d.sum(),daily=np.mean(w.diagonal()/d.diagonal()),
                cross=(w.sum()-w.trace())/cross if cross else np.nan)


def score(period):
    dates,y,pred,peers,iq,bins = read(period)
    days,ids,sizes = np.unique(dates,return_inverse=True,return_counts=True)
    edges = np.r_[0,sizes.cumsum()]
    mask = check.review.sparse_four() if len(days)==50 else None
    statistics, matrices, by_date = {},{},{}
    for name,s in pred.items():
        result, wins,den,center,inner = check.ev.block_metrics(y,dates,s)
        sd = v.price.stock.center(s,ids)[2]
        if name==BASE:
            loc,scale = center,sd
        independent = name=="independent"
        np.testing.assert_allclose(center,0. if independent else loc,atol=1e-10,rtol=0.)
        np.testing.assert_allclose(sd,1. if independent else scale,atol=1e-10,rtol=0.)
        statistics[name] = {k:result[k] for k in check.METRICS}
        if mask is not None:
            statistics[name]["four"] = np.mean(check.ev.quadratic(mask,wins)/check.ev.quadratic(mask,den))
        matrices[name],by_date[name] = wins,inner
    # Arithmetic average of separately scored perturbations, never an ensemble prediction.
    matrices[FAKE] = np.mean([matrices[k] for k in v.NULLS],axis=0)
    by_date[FAKE] = np.mean([by_date[k] for k in v.NULLS],axis=0)
    statistics[FAKE] = {k:np.mean([statistics[n][k] for n in v.NULLS]) for k in statistics[BASE]}
    windows, partitions, tests, daily, streams = [],[],[],[],{}
    counts = check.dm.bootstrap_counts(len(days),v.SEED+list(v.WINDOWS).index(period),reps=3000)
    for name,metrics in statistics.items():
        delta = {"delta_"+k:m-statistics[BASE][k] for k,m in metrics.items()}
        windows.append(dict(period=period,model=name,**metrics,**delta))
        for j,band in enumerate(v.BANDS):
            active = bins==j
            local = conditional(matrices[name],den,active)
            base = conditional(matrices[BASE],den,active)
            changes = {"delta_"+k:local[k]-base[k] for k in local}
            partitions.append(dict(period=period,band=band,model=name,dates=int(active.sum()),
                                   rows=int(sizes[active].sum()),**local,**changes))
        for ref in REFERENCES if name==MAIN else [BASE]:
            stats,boot = check.paired(matrices[name]-matrices[ref],den,counts,mask)
            change = by_date[name]-by_date[ref]
            dayboot = counts@change/len(change)
            low,high = np.quantile(dayboot,[.025,.975])
            tests.append(dict(period=period,model=name,reference=ref,**stats,daily=change.mean(),
                              day_win=(change>1e-12).mean(),daily_lo95=low,daily_hi95=high))
            streams[(name,ref)] = (boot,dayboot)
    for i,date in enumerate(days):
        keep = slice(edges[i],edges[i+1])
        sim = similarity(pred[MAIN][keep],pred[BASE][keep],{k:s[keep] for k,s in peers.items()})
        daily.append(dict(period=period,date=date,iqr=iq[i],band=v.BANDS[bins[i]],**sim,
                          **{k:m[i] for k,m in by_date.items()}))
    return windows,partitions,tests,daily,streams


def combine(folds,bands,days,streams):
    summaries,limits,volatility,sims = [],[],[],[]
    variables = ["corr_"+k for k in RIVAL]+["beyond_V21_sd","beyond_scaled_sd","extra_fraction"]
    for split,periods in GROUPS.items():
        summary,ci = check.aggregate(folds,streams,periods)
        limits.append(ci.assign(split=split))
        sample = bands[bands.period.isin(periods)]
        groups = sample.groupby(["model","band"],sort=False)
        means = groups[["pooled","daily","cross","delta_pooled","delta_daily","delta_cross"]].mean()
        means["dates"] = groups.dates.sum()
        means["daily_wins"] = groups.delta_daily.apply(lambda s:(s>1e-12).sum())
        volatility.append(means.reset_index().assign(split=split))
        wide = means.delta_daily.unstack("band")[list(v.BANDS)]
        summary["worst_delta_daily"] = summary.model.map(wide.min(axis=1))
        summary["stress_delta_daily"] = summary.model.map(wide @ np.array([1/6,1/6,2/3]))
        summaries.append(summary.assign(split=split))
        sample = days[days.period.isin(periods)]
        for band in ["all",*v.BANDS]:
            obs = sample if band=="all" else sample[sample.band==band]
            sims.append(dict(split=split,band=band,days=len(obs),**obs[variables].mean().to_dict(),
                             **{k+"_median":m for k,m in obs[variables].median().items()}))
    return [pd.concat(group,ignore_index=True) for group in [summaries,limits,volatility]]+[pd.DataFrame(sims)]


def gate(summary,vol):
    scores = summary.set_index(["split","model"])
    regimes = vol.set_index(["split","model","band"])
    rows = []
    def add(split,condition,value,minimum=0.,strict=True):
        ok = value>minimum+1e-12 if strict else value>=minimum-1e-12
        rows.append(dict(split=split,condition=condition,value=value,threshold=minimum,
                         relation=">" if strict else ">=",passed=bool(ok)))
    for group in GROUPS:
        row = scores.loc[group,MAIN]
        for item in CENTRAL:
            add(group,item,row["delta_"+item])
            if group=="rolling":
                add(group,item+"_win_folds",row[item+"_wins"],2,False)
        if group=="rolling":
            for item in ["cross","four"]:
                add(group,item,row["delta_"+item])
            for alt in ["scaled20",FAKE]:
                add(group,"pooled_over_"+alt,row.pooled-scores.loc[(group,alt),"pooled"])
                add(group,"high_daily_over_"+alt,regimes.loc[(group,MAIN,"high"),"daily"]
                    -regimes.loc[(group,alt,"high"),"daily"])
        add(group,"high_daily_win_folds",regimes.loc[(group,MAIN,"high"),"daily_wins"],
            1 if group=="frozen" else 2,False)
        add(group,"worst_band_daily",row.worst_delta_daily,-.001,False)
    return pd.DataFrame(rows)


def run():
    folds,bands,tests,days,streams = [],[],[],[],{}
    for k in v.WINDOWS:
        a,b,c,d,streams[k] = score(k)
        folds.extend(a)
        bands.extend(b)
        tests.extend(c)
        days.extend(d)
        print(k,{t["model"]:round(t["delta_pooled"],7) for t in a
                 if t["model"] in [MAIN,"global20","scaled20",FAKE]},flush=True)
    table = dict(folds=pd.DataFrame(folds),bands=pd.DataFrame(bands),paired=pd.DataFrame(tests),
                 daily=pd.DataFrame(days))
    summary,bounds,vol,sim = combine(table["folds"],table["bands"],table["daily"],streams)
    criteria = gate(summary,vol)
    table.update(summary=summary,uncertainty=bounds,band_summary=vol,similarity=sim,criteria=criteria)
    for name,df in table.items():
        v.save(df,name+".csv")
    files = [Path(__file__),Path(v.__file__),Path(check.__file__),Path(v.price.__file__),
             Path(__file__).with_name("test_v33.py"),v.OUT/"protocol.md",v.OUT/"windows.csv",
             v.OUT/"criteria.csv",v.OUT/"summary.csv",v.OUT/"similarity.csv"]
    check.dm.save_json(v.RECORD,dict(primary=MAIN,training_end="origin-2",seed=v.SEED,blend=v.BLEND,
                    shrink_days=v.SHRINK_DAYS,thresholds=[1/3,2/3],floor=.005,permute_blocks=25,
                    negative_controls=v.NULLS,windows=v.WINDOWS,models=v.NAMES,inputs=v.FIELDS,
                    scaled=v.SCALED,settings=v.price.SETTINGS,validation_used=False,test_used=False,
                    validation_eligible=bool(criteria.passed.all()),bootstrap=dict(block_length=5,draws=3000),
                    sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}))
    print(criteria.to_string(index=False),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        run()
