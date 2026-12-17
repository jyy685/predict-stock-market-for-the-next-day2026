"""V27. Daily ordinal rank experts trained only from complete Train transitions."""
import argparse
from dataclasses import dataclass
import gc
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.special import expit
from threadpoolctl import threadpool_limits

import features_v14 as price
import grid_v19 as grid
import stock_v12 as stock
import targets_v27 as tx

KEYS = ["sample_id", "date_enc", "Stk_enc"]
PRICE = [*price.FRESH, *price.SHAPE, *price.ORDER, *price.LEVEL, *price.FLOW]
ACTIVITY = [*grid.TICK, *grid.FLOW]
INPUTS = [*PRICE, *ACTIVITY]
assert len(INPUTS) == len(set(INPUTS)) == 45
SETTINGS = {**stock.SETTINGS, "n_jobs": 3}
FORBIDDEN = {"label", "up_lag0", "ordinal", "raw_rank", "rate", "positives", "V21", "feature013"}
PRIMARY = {100:[("100", 100, 149),("frozen", 150, 249)], 150:[("150", 150, 199)], 200:[("200", 200, 249)]}
SECONDARY = {k:[(f"offset_{k}", k, k+49)] for k in (75, 125, 175, 225)}
SECONDARY.update({250:[("validation", 250, 274)],50:[("early", 50, 274)]})
WINDOWS = {p:(k,a,b) for k, rows in {**PRIMARY, **SECONDARY}.items() for p,a,b in rows}


def guard(nodes):
    if FORBIDDEN.intersection(nodes):
        raise ValueError("Outcomes or future fields in node features")
    if (not nodes.date_enc.is_monotonic_increasing or not nodes.sample_id.is_unique
            or nodes.duplicated(["date_enc", "Stk_enc"]).any()):
        raise ValueError("Node order or identities are invalid")
    if not np.isfinite(nodes[INPUTS].to_numpy()).all():
        raise ValueError("Nonfinite node features")


def nodes(split):
    if split not in ("Train","Validation"):
        raise ValueError("Historical snapshots only")
    frame = pd.read_parquet(Path("outputs/v14")/f"{split}_features.parquet",columns=KEYS+PRICE)
    grid_frame = pd.read_parquet(Path("outputs/v19")/f"{split}_node.parquet",columns=KEYS+ACTIVITY)
    raw = pd.read_parquet(f"{split}.parquet",columns=KEYS).sort_values(["date_enc","Stk_enc"])
    for key in KEYS:
        np.testing.assert_array_equal(frame[key],grid_frame[key])
        np.testing.assert_array_equal(frame[key],raw[key])
    frame[ACTIVITY] = grid_frame[ACTIVITY]
    guard(frame)
    return frame


def band(x):
    return np.clip(np.floor(3*np.asarray(x)).astype(int), 0, 2)


def shuffled(rank, labels, dates, seed):
    """Exchange magnitudes only inside the same date and the same binary outcome."""
    rng = np.random.default_rng(seed)
    group = 2*dates.astype(np.int64)+labels.astype(np.int64)
    order = np.argsort(group,kind="stable")
    src = np.lexsort((rng.random(len(group)),group))
    np.testing.assert_array_equal(group[src],group[order])
    dest = np.empty_like(rank)
    dest[order] = rank[src]
    return dest


def weights(dates, y):
    labels = np.asarray(y,dtype=np.int64)
    key = 2*dates.astype(np.int64) + labels
    n = np.bincount(key,minlength=2*(int(dates.max())+1))
    both = n[key^1] > 0
    w = 1./n[key[both]]
    if not len(w):
        raise ValueError("No balanced training day")
    return both, w/w.mean()


def classifier(x, dates, labels):
    active, weight = weights(dates,labels)
    run = lgb.LGBMClassifier(**SETTINGS)
    run.fit(x if active.all() else x.loc[active],labels[active],sample_weight=weight)
    return run


def experts(x, dates, rank):
    return tuple(classifier(x,dates,(rank>cut).astype(np.int8)) for cut in tx.THRESHOLDS)


@dataclass
class Fit:
    stop: int
    ordinal: tuple
    raw: tuple
    binary: object
    placebos: dict
    bands: tuple
    audit: dict


def fit(history, source, stop, compare=False, null_seeds=(tx.SEED,)):
    """Use caller-provided 0..stop Train fields and same-day features from 0..stop-1 only.

    source has the raw Train columns declared in targets_v27.COLUMNS. The alignment
    mask is applied before any fitting, and raw future fields never enter a tree.
    """
    if stop > 249 or stop < 40 or history.date_enc.max()!=stop-1:
        raise ValueError("Invalid Train prefix")
    guard(history)
    previous = source[source.date_enc<stop]
    for key in KEYS:
        np.testing.assert_array_equal(history[key],previous[key])
    targets, _, checked = tx.calculate(source,stop)
    group_models = ()
    if compare or not checked["proxy_eligible"]:
        strata = band(history.v_change_rank)
        groups = []
        for h in range(3):
            mask = strata==h
            groups.append(classifier(history.loc[mask,INPUTS],history.date_enc.to_numpy()[mask],
                                     previous.label.to_numpy(np.int8)[mask]))
        group_models = tuple(groups)
    if not checked["proxy_eligible"]:
        return Fit(stop,(),(),None,{},group_models,checked)
    ix = pd.Index(history.sample_id).get_indexer(targets.sample_id)
    if (ix<0).any() or np.any(np.diff(ix)<=0):
        raise ValueError("Target identity mismatch")
    np.testing.assert_array_equal(history.date_enc.to_numpy()[ix],targets.date_enc)
    x = history.iloc[ix][INPUTS]
    y = targets.label.to_numpy(np.int8)
    dates = targets.date_enc.to_numpy()
    rank = targets.ordinal.to_numpy()
    main = experts(x,dates,rank)
    if not compare:
        return Fit(stop,main,(),None,{},group_models,checked)
    plain = classifier(x,dates,y)
    unadjusted = experts(x,dates,targets.raw_rank.to_numpy())
    placebos = {seed:experts(x,dates,shuffled(rank,y,dates,seed)) for seed in null_seeds}
    return Fit(stop,main,unadjusted,plain,placebos,group_models,checked)


def within(x, ids):
    groups = np.bincount(ids)
    avg = np.bincount(ids,weights=x)/np.maximum(groups,1)
    delta = x-avg[ids]
    scale = np.sqrt(np.bincount(ids,weights=delta*delta)/np.maximum(groups,1))
    return delta/np.maximum(scale[ids],1e-12)


def contexts(models,x,ids):
    return np.column_stack([within(f.predict_proba(x,raw_score=True),ids) for f in models])


def components(model, obs):
    """Label-free stock scores. No prior predictions are used in this step."""
    guard(obs)
    if obs.date_enc.min()<model.stop+2:
        raise ValueError("A full purge day is required")
    ids = np.unique(obs.date_enc,return_inverse=True)[1]
    x = obs[INPUTS]
    parts = {}
    if model.bands:
        h = band(obs.v_change_rank)
        pred = np.zeros(len(h),float)
        for b, branch in enumerate(model.bands):
            mask = h==b
            if mask.any():
                pred[mask] = branch.predict_proba(x.loc[mask],raw_score=True)
        parts["band"] = within(within(pred,3*ids+h),ids)
    if model.ordinal:
        parts["ordinal"] = contexts(model.ordinal,x,ids)
        parts["independent"] = within(parts["ordinal"].mean(axis=1),ids)
    if model.binary is not None:
        parts["binary"] = within(model.binary.predict_proba(x,raw_score=True),ids)
        parts["raw"] = contexts(model.raw,x,ids)
        for i, (_, branches) in enumerate(model.placebos.items()):
            parts["shuffle" if i==0 else f"extra{i}"] = contexts(branches,x,ids)
    return parts


def interpolate(scores, mu, ids):
    """Softly select the stock rank boundary corresponding to a predicted rising share."""
    q = np.clip(expit(-mu), .25, .75)
    w = np.maximum(0.,1.-np.abs(q[:,None]-np.array(tx.THRESHOLDS))*4)
    np.testing.assert_allclose(w.sum(axis=1),1.,rtol=0.,atol=1e-12)
    return within(np.sum(scores*w[ids],axis=1),ids)


def combine(baseline, dates, parts, strength=.20):
    if not 0. <= strength <= 1.:
        raise ValueError("Blend weight out of bounds")
    base = np.asarray(baseline,dtype=float)
    if not np.isfinite(base).all() or base.shape!=(len(dates),):
        raise ValueError("Invalid benchmark shape")
    ids = np.unique(dates,return_inverse=True)[1]
    mu, residual, sd = stock.center(base,ids)
    if np.min(sd)<1e-10:
        raise ValueError("Baseline has no stock variation")
    z = residual/sd[ids]

    def mix(v,fraction=strength):
        new = mu[ids] + sd[ids]*within((1.-fraction)*z+fraction*v,ids)
        center, _, scale = stock.center(new,ids)
        np.testing.assert_allclose(center,mu,atol=1e-10,rtol=0.)
        np.testing.assert_allclose(scale,sd,atol=1e-10,rtol=0.)
        return new

    suffix = str(int(round(strength*100)))
    outputs = {"V21": base}
    for name, array in parts.items():
        if name=="independent":
            outputs["independent"] = array
            outputs["replace"] = mix(array,1.)
            outputs["equal"+suffix] = mix(array)
        elif name in ("binary","band"):
            outputs[name+suffix] = mix(array)
        else:
            outputs[name+suffix] = mix(interpolate(array,mu,ids))
            if name=="ordinal":
                outputs["median"+suffix] = mix(array[:,1])
    return outputs


def apply(model, obs, baseline, strength=.20):
    """Pure application to a caller-supplied panel. Returns the fixed stock-only update."""
    values = combine(baseline,obs.date_enc.to_numpy(),components(model,obs),strength)
    tag = "ordinal" if model.ordinal else "band"
    return values[tag+str(int(round(100*strength)))]


def vol_map(train, obs):
    def daily(x):
        r = x.loc[x.v_missing.eq(0)].groupby("date_enc").v_ret
        return r.quantile(.75)-r.quantile(.25)
    ref = daily(train)
    edges = ref.quantile([1/3,2/3]).to_numpy()
    market = np.searchsorted(edges,obs.date_enc.map(daily(obs)).to_numpy())
    usable = obs.v_missing.eq(0)
    r = obs.v_range.where(usable).groupby(obs.date_enc)
    percentile = (r.rank(method="average")-.5) / r.transform("count")
    stock_level = np.where(usable,band(percentile.fillna(.5)), -1)
    return market.astype(np.int8),stock_level.astype(np.int8)


def store_period(model, train, obs, period):
    origin,a,b = WINDOWS[period]
    if model.stop!=origin-2 or a<origin or b>274 or obs.date_enc.min()!=a or obs.date_enc.max()!=b:
        raise ValueError("Wrong evaluation window")
    parts = components(model,obs)
    with np.load(Path("outputs/v21") / f"{period}.npz") as f:
        dates, base = f["date"], f["V21"]
    np.testing.assert_array_equal(dates,obs.date_enc)
    scores = combine(base,dates,parts)
    if "ordinal20" in scores:
        for w in (.10,.30):
            key = f"ordinal{int(w*100)}"
            # The two sensitivity arrays are stored for a prespecified robustness pass.
            # They are excluded from the primary and diagnostic score reports.
            raw = {"ordinal":parts["ordinal"]}
            scores[key] = combine(base,dates,raw,w)[key]
    market, by_stock = vol_map(train,obs)
    # No outcomes in this cache, including the validation branch.
    np.savez_compressed(tx.CACHE/f"{period}.npz",date=dates,market=market,stock=by_stock,
                        source_end=model.stop,**scores)
    print(period,len(dates),list(scores),flush=True)


def run(diagnostics=False):
    tx.CACHE.mkdir(parents=True,exist_ok=True)
    training = nodes("Train")
    validation = nodes("Validation") if diagnostics else None
    schedule = SECONDARY if diagnostics else PRIMARY
    archive = pd.read_csv(tx.OUT/"alignment.csv").set_index("origin")
    for origin, periods in schedule.items():
        stop = origin-2
        history = training.loc[training.date_enc<stop]
        model = fit(history,tx.prefix(stop),stop,compare=True)
        for col in ["source_end","feature_end","agreed","eligible","separated_days","passed","proxy_eligible"]:
            if model.audit[col]!=archive.loc[origin,col]:
                raise ValueError("Target audit drift: "+col)
        print("fitted",origin,model.audit["eligible"],flush=True)
        for period,a,b in periods:
            if b<250:
                obs = training.loc[training.date_enc.between(a,b)]
            elif a>=250:
                obs = validation.loc[validation.date_enc.between(a,b)]
            else:
                obs = pd.concat([training.loc[training.date_enc>=a],validation.loc[validation.date_enc<=b]],
                                ignore_index=True)
            store_period(model,history,obs,period)
            del obs
        del model, history
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostics",action="store_true")
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with threadpool_limits(limits=3):
        run(parser.parse_args().diagnostics)
