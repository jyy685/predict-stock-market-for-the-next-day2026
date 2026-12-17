"""V33. Partial pooling of low- and high-dispersion stock models, Train-only first stage."""
from dataclasses import dataclass
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from threadpoolctl import threadpool_limits

import ordinal_v27 as price

OUT = Path("Results/V33")
CACHE = Path("outputs/v33")
RECORD = Path("experiments/volatility_v33.json")
BASE = "V21"
MAIN = "shrink20"
SEED = 331215
CONTROL_COUNT = 4
SHRINK_DAYS = 60.
BLEND = .20
LOW, MIDDLE, HIGH = 0,1,2
BANDS = ("low","medium","high")
SCALED = ["v_ret","v_gap","v_intra","v_range","v_absgap","v_excursion",
          "v_pullback","v_bounce","v_gap_active","v_ret_active"]
FIELDS = list(price.INPUTS)
KEYS = list(price.KEYS)
NULLS = [f"placebo_{i}" for i in range(CONTROL_COUNT)]
NAMES = [BASE, MAIN, "global20", "scaled20", "high20", "local20","independent", *NULLS]
ROLLING = ["100","150","200"]
OFFSETS = ["offset_75","offset_125","offset_175"]
WINDOWS = {"100":(100,100,149),"frozen":(100,150,249),"150":(150,150,199),"200":(200,200,249),
           **{f"offset_{k}":(k,k,k+49) for k in (75,125,175)}}
assert set(SCALED).issubset(FIELDS) and len(FIELDS)==45


def save(frame, name):
    OUT.mkdir(parents=True,exist_ok=True)
    frame.to_csv(OUT/name,index=False,float_format="%.10f",lineterminator="\n")


def truth(frame):
    """Attach the raw Train label only after confirming the historical snapshot identities."""
    y = pd.read_parquet("Train.parquet",columns=KEYS+["label"])
    y = y.sort_values(["date_enc","Stk_enc"]).reset_index(drop=True)
    for k in KEYS:
        np.testing.assert_array_equal(frame[k],y[k])
    if not y.label.isin([0,1]).all() or y.date_enc.max()!=249:
        raise ValueError("Train labels are unavailable")
    return y.label.to_numpy(np.int8)


def dispersion(frame):
    price.guard(frame)
    valid = frame.v_missing.eq(0)
    selected = frame.loc[valid].groupby("date_enc").v_ret
    width = selected.quantile(.75)-selected.quantile(.25)
    np.testing.assert_array_equal(width.index,frame.date_enc.unique())
    if not np.isfinite(width).all() or (width<0).any():
        raise ValueError("Invalid daily spread")
    return width


def scale(frame, width):
    divisor = frame.date_enc.map(width).to_numpy(np.float32)
    if not np.isfinite(divisor).all():
        raise ValueError("Missing contemporaneous spread")
    out = frame[FIELDS].copy()
    out[SCALED] = out[SCALED].to_numpy(np.float32)/np.maximum(divisor[:,None],.005)
    return out


def regimes(width, limits):
    if len(limits)!=2 or limits[1]<=limits[0] or not np.isfinite(limits).all():
        raise ValueError("Regime cutoffs need positive separation")
    return np.searchsorted(limits,width.to_numpy(),side="left")


def placebo(regime, seed):
    """Keep the number of training days in each bin exact, even within short local blocks."""
    random = np.random.default_rng(seed)
    out = regime.copy()
    for start in range(0,len(out),25):
        out[start:start+25] = random.permutation(regime[start:start+25])
    np.testing.assert_array_equal(np.bincount(out),np.bincount(regime))
    return out


@dataclass
class Hierarchical:
    stop: int
    limits: np.ndarray
    counts: np.ndarray
    raw: object
    scaled: object
    local: dict
    controls: dict
    moved: dict


def fit(frame, labels, controls=False):
    """Fit using only a complete labeled Train prefix. V21 never enters this routine."""
    price.guard(frame)
    stop = int(frame.date_enc.max())
    if stop<48 or stop>249 or frame.date_enc.min()!=0 or frame.date_enc.nunique()!=stop+1:
        raise ValueError("Expected the complete historical prefix")
    y = np.asarray(labels)
    if y.shape!=(len(frame),) or not np.isin(y,[0,1]).all():
        raise ValueError("Invalid aligned binary outcomes")
    d = frame.date_enc.to_numpy(int)
    if (np.bincount(d,weights=y)==0).any() or (np.bincount(d,weights=1-y)==0).any():
        raise ValueError("Missing label class on a fitting date")
    width = dispersion(frame)
    limits = width.quantile([1/3,2/3]).to_numpy()
    bands = regimes(width,limits)
    count = np.bincount(bands,minlength=3)
    if np.min(count)<5:
        raise ValueError("Too few training days")
    raw = price.classifier(frame[FIELDS],d,y) if controls else None
    x = scale(frame,width)
    global_model = price.classifier(x,d,y)

    def pair(group):
        result = {}
        for k in (LOW,HIGH):
            mask = group[d]==k
            result[k] = price.classifier(x.loc[mask],d[mask],y[mask])
        return result

    anchored = pair(bands)
    fake, moved = {}, {}
    if controls:
        for j,name in enumerate(NULLS):
            relabeled = placebo(bands,SEED + stop*100 + j)
            moved[name] = float(np.mean(relabeled!=bands))
            fake[name] = pair(relabeled)
    return Hierarchical(stop,limits,count,raw,global_model,anchored,fake,moved)


def unit(x, ids):
    return price.within(np.asarray(x,float),ids)


def blend(global_scores, experts, ids, region, count, hard=False, high_only=False):
    """Blend standardized model outputs. The middle band always uses the global fit."""
    out = global_scores.copy()
    for band in (LOW,HIGH):
        if high_only and band!=HIGH:
            continue
        mask = region==band
        if not mask.any():
            continue
        mass = 1. if hard else count[band]/(count[band]+SHRINK_DAYS)
        out[mask] = (1.-mass)*global_scores[mask] + mass*experts[band][mask]
    return unit(out,ids)


def stock_scores(model, frame):
    """The observable IQR is the only selector. Each date is independent at inference."""
    price.guard(frame)
    if frame.date_enc.min()<model.stop+2:
        raise ValueError("Missing one-day embargo")
    width = dispersion(frame)
    dates, ids = np.unique(frame.date_enc.to_numpy(),return_inverse=True)
    np.testing.assert_array_equal(dates,width.index)
    regime = regimes(width,model.limits)
    block = regime[ids]
    x = scale(frame,width)
    common = unit(model.scaled.predict_proba(x,raw_score=True),ids)

    def local(models):
        return {k:unit(fitted.predict_proba(x,raw_score=True),ids) for k,fitted in models.items()}

    specialists = local(model.local)
    scores = {MAIN:blend(common,specialists,ids,block,model.counts)}
    if model.raw is not None:
        scores["global20"] = unit(model.raw.predict_proba(frame[FIELDS],raw_score=True),ids)
        scores["scaled20"] = common
        scores["local20"] = blend(common,specialists,ids,block,model.counts,hard=True)
        scores["high20"] = blend(common,specialists,ids,block,model.counts,high_only=True)
        for name, pair in model.controls.items():
            scores[name] = blend(common,local(pair),ids,block,model.counts)
    return scores, width.to_numpy(), regime, ids


def combine(scores, base, ids):
    original = np.asarray(base,float)
    if len(original)!=len(ids) or not np.isfinite(original).all():
        raise ValueError("Unusable benchmark")
    mu, r, sd = price.stock.center(original,ids)
    if sd.min()<1e-10:
        raise ValueError("Benchmark must have within-date variation")
    z = r/sd[ids]
    out = {BASE:original,"independent":scores[MAIN]}
    for name, s in scores.items():
        u = unit((1.-BLEND)*z+BLEND*s,ids)
        out[name] = mu[ids]+sd[ids]*u
        center,_,std = price.stock.center(out[name],ids)
        np.testing.assert_allclose(center,mu,atol=1e-10,rtol=0.)
        np.testing.assert_allclose(std,sd,atol=1e-10,rtol=0.)
    return out


def apply(model, frame, baseline):
    """Pure function over caller-provided, date-sorted, complete snapshots."""
    scores,_,_,ids = stock_scores(model,frame)
    return combine(scores,baseline,ids)[MAIN]


def cache_period(period, model, obs, y):
    if period not in WINDOWS:
        raise ValueError("Only predeclared Train windows may be scored")
    origin,first,last = WINDOWS[period]
    if last>249 or model.stop!=origin-2:
        raise ValueError("Window outside Train")
    np.testing.assert_array_equal(obs.date_enc.unique(),np.arange(first,last+1))
    scores, width, groups, ids = stock_scores(model,obs)
    with np.load(Path("outputs/v21")/f"{period}.npz") as f:
        np.testing.assert_array_equal(f["date"],obs.date_enc)
        np.testing.assert_array_equal(f["label"],y)
        base = f[BASE]
    estimates = combine(scores,base,ids)
    if set(estimates)!=set(NAMES):
        raise ValueError("Missing negative controls")
    # Publish complete archives so a concurrent evaluator cannot read a partial zip file.
    partial = CACHE/f"{period}.tmp.npz"
    np.savez_compressed(partial,date=obs.date_enc.to_numpy(),iqr=width,bin_id=groups,
                        stop=model.stop,**estimates)
    partial.replace(CACHE/f"{period}.npz")
    return dict(period=period,origin=origin,stop=model.stop,low=model.limits[0],high=model.limits[1],
                **{f"train_{k}":int(model.counts[j]) for j,k in enumerate(BANDS)},
                **{f"score_{k}":int((groups==j).sum()) for j,k in enumerate(BANDS)},
                low_weight=model.counts[0]/(model.counts[0]+SHRINK_DAYS),
                high_weight=model.counts[2]/(model.counts[2]+SHRINK_DAYS),
                **{k+"_changed":v for k,v in model.moved.items()})


def run():
    CACHE.mkdir(exist_ok=True,parents=True)
    history = price.nodes("Train")
    y = truth(history)
    origins = list(dict.fromkeys(p[0] for p in WINDOWS.values()))
    rows = []
    for origin in origins:
        keep = history.date_enc<=origin-2
        model = fit(history.loc[keep],y[keep],controls=True)
        for period,(k,a,b) in WINDOWS.items():
            if origin!=k:
                continue
            mask = history.date_enc.between(a,b)
            rows.append(cache_period(period,model,history.loc[mask],y[mask]))
            print(period,model.stop,model.counts,model.limits,flush=True)
        del model
        gc.collect()
    save(pd.DataFrame(rows),"windows.csv")


if __name__=="__main__":
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with threadpool_limits(limits=3):
        run()
