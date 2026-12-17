"""V37. Intraday share of robust range and overnight variation in a single day."""
from dataclasses import dataclass
from hashlib import blake2b
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.optimize import linear_sum_assignment

import amplitude_v32 as common
import candle_range as candle
import price_v14 as price

pa.set_cpu_count(2)
pa.set_io_thread_count(2)
ROOT,CACHE = Path("Results/V37"),Path("outputs/v37")
RECORD = Path("experiments/overnight_v37.json")
MAX_SHIFT,SEED,REPS = .08,20261237,24
B,Z,KEYS,RAW = common.B,common.Z,common.KEYS,common.RAW
CONTROL = [*B,*Z,"A","T"]
INPUT = [*CONTROL,"R"]
V14 = ["v_ret","v_gap","v_intra","v_range","v_pullback","v_bounce","v_missing","v_lag"]
TOL = 5e-6


def interval(open_prev,close_open,high_open,low_open):
    """Garman-Klass range estimate and squared log overnight return."""
    o,c,h,l = np.broadcast_arrays(*[np.asarray(x,float) for x in
                                     (open_prev,close_open,high_open,low_open)])
    ratios = np.stack([o,c,h,l])
    if (not np.isfinite(ratios).all() or (ratios<=0).any()
            or (h<np.maximum(c,1)-TOL).any() or (l>np.minimum(c,1)+TOL).any()):
        raise ValueError("OHLC ratios are not physically ordered")
    h = np.maximum(h,np.maximum(c,1.))
    l = np.minimum(l,np.minimum(c,1.))
    night = np.log(o)**2
    intra = .5*np.log(h/l)**2-(2*np.log(2.)-1)*np.log(c)**2
    if np.min(intra)<-1e-14:
        raise ValueError("Negative range variance")
    return night,np.maximum(intra,0.)


def weighted_side(night,intra,side,repeats):
    """Return a robust variance level, source shares and the matched exchange null."""
    n,d = np.asarray(night,float),np.asarray(intra,float)
    if (n.ndim!=1 or d.shape!=n.shape or len(n)<2 or np.min(n)<0 or np.min(d)<0
            or np.min(n+d)<=0 or not np.isfinite(n+d).all()):
        raise ValueError("Insufficient or invalid observations")
    order = np.lexsort((n,d))
    n,d = n[order],d[order]
    energy = n+d
    cap = np.quantile(energy,.9)
    w = np.minimum(energy,cap)
    p = w/w.sum()
    share = d/energy
    r = p@share
    complement = p@(n/energy)
    np.testing.assert_allclose(r+complement,1.,atol=1e-12,rtol=0)
    stats = dict(cond_mean=w.mean(),cap=cap,intra_share=r,night_share=complement,
                 overnight_only=np.mean(d==0),intraday_only=np.mean(n==0))
    if repeats:
        # Both the total weights and the null distribution are invariant to row order.
        raw = np.column_stack([n,d]).astype("<f8").tobytes()
        digest = blake2b(raw,digest_size=16).digest()
        rng = np.random.default_rng([SEED,side,*np.frombuffer(digest,dtype="<u4").tolist()])
        signs = rng.integers(0,2,size=(repeats,len(n)),dtype=np.int8)*2-1
        fake = .5+signs@(p*(share-.5))
    else:
        fake = np.empty(0)
    return stats,fake


def sources(moves,night,intra,repeats=0):
    if np.any(moves==0) or moves.shape!=night.shape or moves.shape!=intra.shape:
        raise ValueError("Need aligned nonflat moves and variance proxies")
    result = {}
    null = np.zeros(repeats)
    for side,key in enumerate(["up","down"]):
        mask = moves>0 if side==0 else moves<0
        info,fake = weighted_side(night[mask],intra[mask],side,repeats)
        result.update({k+"_"+key:v for k,v in info.items()})
        result["n_"+key] = int(mask.sum())
        null += .5*fake
    result["R"] = .5*(result["intra_share_up"]+result["intra_share_down"])
    result["T"] = .25*(np.log(result["cond_mean_up"])+np.log(result["cond_mean_down"]))
    if not np.all((null>=-1e-12)&(null<=1+1e-12)):
        raise ValueError("Invalid flipped shares")
    return result,null


def snapshot(raw,cache=None,repeats=0):
    if list(raw)!=RAW or not np.isfinite(raw.to_numpy()).all():
        raise ValueError("Expected only finite unlabelled raw features")
    o,h,l,_,r,_,lag = raw.to_numpy(float).T
    keep = (o!=0)&(h!=0)&(l!=0)&(r!=0)
    o,h,l,r,flag = [v[keep] for v in (o,h,l,r,lag)]
    q = price.estimate(o,r,flag)
    m,gap,body = price.infer(o,r,q)
    op,co = 1+gap,1+body
    np.testing.assert_allclose(op*co,1+m,atol=1e-12,rtol=0)
    valid,hi,lo,move,_,_,_ = candle.geometry(o,h,l)
    np.testing.assert_allclose(move,q["o0"]-o[valid],atol=1e-5,rtol=0)
    hc,lc = np.ones(len(o)),np.ones(len(o))
    hc[valid] += hi*q["a"]
    lc[valid] -= lo*q["a"]
    ho,loo = hc*co,lc*co
    # V14 reports width, pullback and bounce relative to the previous close.
    upper,lower = (hc-1)*(1+m),(1-lc)*(1+m)
    width = upper+lower
    if cache is not None:
        if list(cache)!=V14 or len(cache)!=len(raw):
            raise ValueError("V14 cache mismatch")
        np.testing.assert_array_equal(cache.v_missing,~keep)
        np.testing.assert_array_equal(cache.v_lag,np.where(lag>=0,lag,.5))
        values = [m.clip(-.15,.15),gap.clip(-.15,.15),body.clip(-.15,.15),
                  width.clip(0,.3),upper.clip(0,.3),lower.clip(0,.3)]
        for k,v in zip(V14[:6],values,strict=True):
            np.testing.assert_allclose(v,cache[k].to_numpy()[keep],atol=2e-8,rtol=0)
    full = np.zeros(len(raw))
    full[keep] = m
    common_day = common.amplitude(full,lag,~keep)
    ok = (flag>=0)&((m>0)==(flag==1))&(m!=0)&(abs(m)<.15)
    flat = ~valid & (h==h.min())&(l==l.max())&(abs(body)<=TOL)
    plausible = ((valid|flat)&(op>0)&(co>0)&(loo>0)&(ho>0)
                 &(ho>=np.maximum(1.,co)-TOL)&(loo<=np.minimum(1.,co)+TOL))
    eligible = ok & plausible & (abs(gap)<.15)&(abs(body)<.15)&(width<.30)
    # Exact O=H=L=C with an overnight move has zero intraday range.
    co_fixed = np.where(flat,1.,co)
    ho_fixed = np.where(flat,1.,ho)
    lo_fixed = np.where(flat,1.,loo)
    n,d = interval(op[eligible],co_fixed[eligible],ho_fixed[eligible],lo_fixed[eligible])
    positive = n+d>0
    result,null = sources(m[eligible][positive],n[positive],d[positive],repeats)
    v24 = np.log((np.ptp(np.quantile(gap,[.25,.75]))+1e-6)/(np.median(width)+1e-6))
    details = dict(n=len(raw),usable=int(positive.sum()),same_ohlc=int((eligible&flat).sum()),
                   invalid_geometry=int((ok&~plausible).sum()),too_wide=int((ok&plausible&~eligible).sum()),
                   zero_var=int((~positive).sum()),neg_gap=int((gap<0).sum()),
                   max_product_error=np.max(abs(op*co-1-m)),open_spread=v24,**common_day,**result)
    if details["usable"]+details["invalid_geometry"]+details["too_wide"]+details["zero_var"]!=int(ok.sum()):
        raise ValueError("Unreconciled price rows")
    return details,null


def history(split="Train",repeats=REPS):
    if split not in ("Train","Validation"):
        raise ValueError("Historical panels only")
    first,last = (0,249) if split=="Train" else (250,274)
    panel = pd.read_parquet(split+".parquet",columns=[*KEYS,*RAW,"label"],use_threads=False)
    panel = panel.sort_values(KEYS[:2]).reset_index(drop=True)
    aux = pd.read_parquet(f"outputs/v14/{split}_features.parquet",columns=KEYS+V14,use_threads=False)
    if (panel.duplicated(KEYS[:2]).any() or panel.sample_id.duplicated().any()
            or not panel.label.isin([0,1]).all()):
        raise ValueError("Invalid historical keys or labels")
    for k in KEYS:
        np.testing.assert_array_equal(panel[k],aux[k])
    np.testing.assert_array_equal(panel.date_enc.unique(),np.arange(first,last+1))
    state = pd.read_parquet(f"outputs/v14/{split}_market.parquet",columns=["gap_iqr","day_range"],
                            use_threads=False)
    baseline = common.dispersion(panel[["date_enc",*RAW]])
    old = pd.read_parquet("outputs/market_v5/daily.parquet",columns=Z,use_threads=False,
                          filters=[("date_enc",">=",first),("date_enc","<=",last)])
    np.testing.assert_array_equal(baseline.index,old.index)
    np.testing.assert_array_equal(baseline.index,state.index)
    for k in Z:
        np.testing.assert_array_equal(baseline[k],old[k])
    rows,placebos = [],[]
    for date,ix in panel.groupby("date_enc").indices.items():
        current = panel.iloc[ix][RAW]
        values,null = snapshot(current,aux.iloc[ix][V14],repeats)
        rows.append(dict(date_enc=int(date),**values))
        placebos.append(null)
    daily = pd.DataFrame(rows).set_index("date_enc").join(baseline)
    np.testing.assert_allclose(daily.open_spread,np.log((state.gap_iqr+1e-6)/(state.day_range+1e-6)),
                               atol=1e-10,rtol=0)
    np.testing.assert_array_equal(daily.n,daily.rising+daily.falling+daily.flat+daily.dropped)
    if not np.isfinite(daily.to_numpy()).all():
        raise ValueError("Nonfinite market snapshot")
    keys = panel[KEYS+["label"]].copy()
    return daily,np.stack(placebos),keys.groupby("date_enc").label.mean().rename("rate"),keys


def inputs(raw):
    if (set(raw)!=set(KEYS+RAW) or raw.empty or raw.date_enc.nunique()!=1
            or raw.sample_id.duplicated().any() or raw.Stk_enc.duplicated().any()):
        raise ValueError("A single unlabelled snapshot is required")
    frame = raw.sort_values("Stk_enc")
    result = common.dispersion(frame[["date_enc",*RAW]])
    values,_ = snapshot(frame[RAW])
    for k in [*B,"A","T","R"]:
        result[k] = values[k]
    return result[INPUT]


def check(x):
    if (list(x)!=INPUT or not x.index.is_monotonic_increasing or not x.index.is_unique
            or x.empty or not np.isfinite(x.to_numpy()).all() or not x.R.between(0,1).all()):
        raise ValueError("Expected a chronological table of observable source factors")


def design(frame,reference):
    return np.column_stack([frame[B].to_numpy(),common.ranks(frame,reference),
                            frame[["A","T"]].to_numpy()])


@dataclass
class Model:
    origin: int
    reference: tuple
    projection: common.Projection

    def predict(self,frame):
        check(frame)
        if frame.index.min()<self.origin:
            raise ValueError("Forecast date overlaps with or precedes training")
        p = self.projection
        level,residual,change = p.predict(design(frame,self.reference),frame.R.to_numpy())
        return pd.DataFrame(dict(control=level,augmented=level+change,change=change,
                                 z_source=residual/p.residual_sd,residual=residual,
                                 shift=np.clip(2*change,-MAX_SHIFT,MAX_SHIFT)),index=frame.index)


def fit_prefix(origin,frame,rate):
    check(frame)
    if (not 20<=origin<=250 or not np.array_equal(frame.index,np.arange(origin-1))
            or not isinstance(rate,pd.Series) or not rate.index.equals(frame.index)
            or not rate.between(0,1).all()):
        raise ValueError("Fit only on Train dates 0 through origin minus two")
    reference = tuple(np.sort(frame[k].to_numpy()) for k in Z)
    coeff = common.Projection.fit(design(frame,reference),frame.R.to_numpy(),rate.to_numpy(float))
    return Model(origin,reference,coeff)


def matched(frame,z):
    check(frame)
    if not frame.index.equals(z.index) or not np.isfinite(z).all():
        raise ValueError("Invalid matching score")
    high,low = frame.loc[z>=.25],frame.loc[z<=-.25]
    valid = np.subtract.outer(high.R.to_numpy(),low.R.to_numpy())>0
    cost = np.zeros_like(valid,dtype=float)
    gaps = {}
    for name,bound in [("breadth",.08),("A",.12),("T",.12)]:
        gap = np.abs(np.subtract.outer(high[name].to_numpy(),low[name].to_numpy()))
        gaps[name] = gap
        cost += gap/bound
        valid &= gap<=bound
    i,j = linear_sum_assignment(np.where(valid,cost,4*(len(z)+1)))
    return [dict(high=high.index[a],low=low.index[b],distance=cost[a,b],
                 **{"gap_"+name:v[a,b] for name,v in gaps.items()})
            for a,b in zip(i,j,strict=True) if valid[a,b]]
