"""V22 price paths and matched turnover contrasts. No prediction or label in snapshot()."""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import rankdata

import price_v14 as price
import grid_v19 as grid

OUT = Path("Results/V22")
CACHE = Path("outputs/v22")
MANIFEST = Path("experiments/breadth_price_v22.json")
SEED = 2026121522
REPS = 100
KEYS = ["sample_id", "Stk_enc", "date_enc"]
F = [f"feature{k:03d}" for k in (1, 2, 3, 11, 12, 13, 14)]
RAW = [*F, "up_lag0"]
PRICE = ["v_ret", "v_intra", "v_gap", "v_lag", "v_missing"]
TICKS = ["tick_log", "tick_unresolved", "turn_grid"]
INPUT = [*RAW, *PRICE, *TICKS]
XCOLS = ["breadth", "late", "turn", "activity", "unscaled"]
ROLL = ("100", "150", "200")
OFFSET = ("offset_75", "offset_125", "offset_175")
WINDOWS = {
    "100": (100,100,149), "150": (150,150,199), "200": (200,200,249),
    "frozen": (100,150,249), "offset_75": (75,75,124), "offset_125": (125,125,174),
    "offset_175": (175,175,224), "validation": (250,250,274), "offset_225": (225,225,274)
}


def save(frame, name, index=False):
    OUT.mkdir(exist_ok=True, parents=True)
    frame.to_csv(OUT/name, index=index, lineterminator="\n", float_format="%.12g")


def rank3(x):
    return np.floor((rankdata(x)-.5)*3/len(x)).astype(int)


def matched(h, active, size, close, move, rng, reps):
    """Keep cells exactly fixed. Real and placebo turnover ranks sum to zero per cell."""
    up = move>0
    values = np.empty_like(h)
    for side in (up,~up):
        values[side] = rank3(abs(move[side]))
    cells = 27*up.astype(int) + 9*values.astype(int) + 3*rank3(size) + rank3(close)
    order = np.argsort(cells,kind="stable")
    c = cells[order]
    bounds = np.r_[0,np.flatnonzero(np.diff(c))+1,len(h)]
    weight = np.zeros(len(h))
    for a,b in zip(bounds,bounds[1:]):
        j = order[a:b]
        weight[j] = (rankdata(active[j])-.5)/(b-a)-.5
    if abs(np.bincount(cells,weights=weight)).max()>1e-9:
        raise ValueError("Matched turnover weights are not centered")
    amount = .5*np.where(up,1./up.sum(),1./(~up).sum())*h
    actual = weight @ amount
    if reps:
        perm = np.argsort(cells[None,:]+rng.random((reps,len(h))),axis=1)
        if not np.array_equal(cells[perm[0]],c):
            raise ValueError("A permutation moved a stock out of its matching cell")
        fake = weight[perm] @ amount[order]
    else:
        fake = np.zeros(0)
    return actual, fake, len(bounds)-1, int((weight!=0).sum())


def snapshot(frame, rng, reps=REPS):
    """Re-estimate raw relative prices and turnover. Use V19 only for feasible close counts."""
    if set(frame)!=set(INPUT) or not np.isfinite(frame[INPUT].to_numpy()).all():
        raise ValueError("Snapshot inputs must be finite and contain no labels or keys")
    o,h,l,t,s,r,liq = frame[F].to_numpy(float).T
    flag = frame.up_lag0.to_numpy(float)
    known = flag>=0
    np.testing.assert_array_equal(frame.v_lag,np.where(known,flag,.5))
    b = np.mean(flag[known]==1)
    keep = (o!=0)&(h!=0)&(l!=0)&(r!=0)
    np.testing.assert_array_equal(keep,frame.v_missing.to_numpy()==0)
    params = price.estimate(o[keep],r[keep],flag[keep])
    move, gap, intra = price.infer(o[keep],r[keep],params)
    for k,v in (("v_ret",move),("v_gap",gap),("v_intra",intra)):
        np.testing.assert_allclose(frame.loc[keep,k],v.clip(-.15,.15),atol=1e-7,rtol=0)
    valid = keep&(t!=0)&(liq!=0)
    tt,_,_ = grid.grid(t[valid])
    np.testing.assert_allclose(frame.loc[valid,"turn_grid"],np.log1p(tt),atol=1e-6,rtol=0)
    activity = np.ptp(np.quantile(tt,[.25,.75]))
    active = np.zeros(len(frame))
    active[valid] = tt
    # V19 stores log of the minimum feasible integer. Unresolved entries were imputed upstream.
    den = np.rint(np.exp(frame.tick_log.to_numpy(float)))
    resolved = valid&(frame.tick_unresolved.to_numpy()==0)&(den>=10)
    eligible = (resolved[keep]&known[keep]&(abs(move)<.15)&(abs(gap)<.15)&(abs(intra)<.15))
    close = den[keep][eligible]
    previous = np.rint(close/(1.+move[eligible]))
    opened = np.rint(close/(1.+intra[eligible]))
    if (np.minimum(previous,opened)<=0).any():
        raise ValueError("Infeasible price count")
    conflict = (close>previous)!=(flag[keep][eligible]==1)
    nonflat = (close!=previous)&(~conflict)
    delta_gap = abs((opened/previous-1.)-gap[eligible])
    delta_ret = abs((close/previous-1.)-move[eligible])
    delta_intra = abs((close/opened-1.)-intra[eligible])
    if max(delta_gap.max(),delta_ret.max(),delta_intra.max())>2e-5:
        raise ValueError("Recovered prices no longer agree with the raw input")
    c,p,u = [x[nonflat] for x in (close,previous,opened)]
    turnover, size, change = (active[keep][eligible][nonflat],s[keep][eligible][nonflat],
                              move[eligible][nonflat])
    up = c>p
    dn = c<p
    counts = dict(n=len(frame),known=int(known.sum()),resolved=int(resolved.sum()),
                  eligible=int(eligible.sum()),usable=len(c),rising=int(up.sum()),falling=int(dn.sum()),
                  flat=int(((close==previous)&~conflict).sum()),conflicts=int(conflict.sum()),
                  mismatch_positive=int((conflict&(close>previous)).sum()),max_gap_error=float(delta_gap.max()),
                  max_return_error=float(delta_ret.max()),max_intraday_error=float(delta_intra.max()),
                  breadth=b,activity=activity)
    if not up.any() or not dn.any():
        return dict(**counts,late=0.,turn=0.,unscaled=0.,single_class=1),np.zeros(reps)
    def balanced(z):
        return .5*(z[up].mean()+z[dn].mean())
    total = abs(u-p)+abs(c-u)
    net = (c-u)/(total+1.)
    level,none,groups,ranked = matched(net,turnover,size,c,change,rng,reps)
    details = dict(
        late=balanced(net),turn=level,unscaled=balanced((c-u)/total),
        late_up=net[up].mean(),late_down=net[dn].mean(),
        low_recover=np.mean(u[up]<p[up]),high_fade=np.mean(u[dn]>p[dn]),
        up_giveback=np.mean(u[up]>c[up]),down_repair=np.mean(u[dn]<c[dn]),
        open_rise=np.mean(u>p),close_rise=np.mean(up),flat_open=np.mean(u==p),
        one_tick_share=np.mean(abs(c-p)==1),matched_cells=groups,ranked=ranked,single_class=0)
    return dict(**counts,**details),none


def read(path,cols):
    return pq.read_table(path,columns=cols,use_threads=False).to_pandas(use_threads=False)


def build(split):
    if split not in ("Train","Validation"):
        raise ValueError("Historical inputs only")
    low,high,n = (0,249,794935) if split=="Train" else (250,274,79904)
    pa.set_cpu_count(2)
    pa.set_io_thread_count(1)
    raw = read(split+".parquet", KEYS+RAW+["label"])
    raw = raw.sort_values(["date_enc","Stk_enc"]).reset_index(drop=True)
    if len(raw)!=n or raw.sample_id.duplicated().any() or raw.duplicated(["date_enc","Stk_enc"]).any():
        raise ValueError("Historical key mismatch")
    np.testing.assert_array_equal(raw.date_enc.unique(),np.arange(low,high+1))
    for path,fields in ((price.CACHE/f"{split}_features.parquet",PRICE),
                        (grid.CACHE/f"{split}_node.parquet",TICKS)):
        source = read(path,KEYS+fields)
        for k in KEYS:
            np.testing.assert_array_equal(source[k],raw[k])
        raw[fields] = source[fields]
        del source
    labels = raw.pop("label").to_numpy()
    dates = raw.date_enc.to_numpy()
    if not np.isin(labels,[0,1]).all():
        raise ValueError("Unexpected labels")
    rng = np.random.default_rng(SEED)
    rows, draws = [], []
    reps = REPS if split=="Train" else 0
    for d,ix in raw.groupby("date_enc",sort=True).indices.items():
        f = raw.iloc[ix][INPUT]
        info,null = snapshot(f,rng,reps)
        if d==low:
            again,_ = snapshot(f.sample(frac=1,random_state=SEED),rng,reps=0)
            for field in XCOLS:
                np.testing.assert_allclose(again[field],info[field],atol=1e-10,rtol=0)
        rows.append(dict(date_enc=int(d),**info,rate=labels[ix].mean(),positives=int(labels[ix].sum())))
        draws.append(null)
    days = pd.DataFrame(rows).set_index("date_enc")
    check = pd.read_parquet(grid.CACHE/f"{split}_daily.parquet",columns=["turn_iqr","resolved"])
    np.testing.assert_array_equal(days.activity,check.turn_iqr)
    np.testing.assert_array_equal(days.resolved,check.resolved)
    if not np.isfinite(days[XCOLS]).all().all():
        raise ValueError("Nonfinite daily input")
    CACHE.mkdir(parents=True,exist_ok=True)
    save(days,split+"_days.csv",index=True)
    np.savez_compressed(CACHE/f"{split}_audit.npz",dates=dates,label=labels,null=np.asarray(draws))
    return days, np.asarray(draws), dates, labels
