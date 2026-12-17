"""Infer daily extreme price events independently of labels and historical predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import rankdata

import candle_range as candle
import price_v14 as price

OUT = Path("Results/V28")
CACHE = Path("outputs/v28")
MANIFEST = Path("experiments/extreme_v28.json")
SEED = 2026121528
KEYS = ["sample_id","date_enc","Stk_enc"]
RAW = [*[f"feature{k:03d}" for k in (1,2,3,11,12,13)],"up_lag0"]
GRID = ["tick_log","tick_unresolved"]
COLUMNS = RAW+GRID
NOMINAL = {"p05":.05,"p08":.08,"p10":.10,"p20":.20}
CASES = ["upper_kept","upper_fade","lower_kept","lower_bounce"]
DIRECTION = np.array([0.,1.,-1.,-1.,1.])
ROLL = ("100","150","200")
OFFSETS = ("offset_75","offset_125","offset_175")
TRAIN = {str(k):(k,k,k+49) for k in (100,150,200)}
TRAIN.update({"frozen":(100,150,249),**{f"offset_{k}":(k,k,k+49) for k in (75,125,175)}})



def save(frame,name,index=False):
    OUT.mkdir(exist_ok=True,parents=True)
    frame.to_csv(OUT/name,index=index,float_format="%.17g",lineterminator="\n")


def percentage(z):
    return (rankdata(z)-.5)/len(z)


def snapshot(g):
    if set(g)!=set(COLUMNS) or not np.isfinite(g[COLUMNS].to_numpy()).all():
        raise ValueError("Finite, label-free snapshot inputs required")
    o,h,l,t,size,r,flag = g[RAW].to_numpy(float).T
    known = flag>=0
    breadth = (flag[known]==1).mean()
    keep = (o!=0)&(h!=0)&(l!=0)&(r!=0)
    x,y,z = o[keep],h[keep],l[keep]
    estimate = price.estimate(x,r[keep],flag[keep])
    m,_,_ = price.infer(x,r[keep],estimate)
    reliable,hi,lo,*_ = candle.geometry(x,y,z)
    flat = (y==y.min())&(z==z.max())&(abs(x-estimate["o0"])<1e-5)
    if (flat&reliable).any():
        raise ValueError("A flat candle cannot have nonzero range")
    top = np.zeros(len(x))
    bottom = np.zeros(len(x))
    top[reliable] = estimate["a"]*hi
    bottom[reliable] = estimate["a"]*lo
    # High and low relative to the inferred previous close.
    peak = (1.+m)*(1.+top)-1.
    trough = 1.-(1.+m)*(1.-bottom)
    conflict = known[keep]&((m>0)!=(flag[keep]==1))
    valid = (reliable|flat)&known[keep]&(~conflict)
    c = np.rint(np.exp(g.tick_log.to_numpy(float)[keep]))
    solved = valid&(c>=10)&(g.tick_unresolved.to_numpy()[keep]==0)
    p = np.rint(c/(1.+m)).clip(min=1)
    high = c+np.rint(c*top)
    low = c-np.rint(c*bottom)
    case_error = np.maximum.reduce((abs(peak-(high/p-1.)),abs(trough-(1.-low/p)),
                                    abs(m-(c/p-1.))))
    if not solved.any() or case_error[solved].max()>2e-5:
        raise ValueError("Raw geometry and grid prices disagree")
    peak[solved] = high[solved]/p[solved]-1.
    trough[solved] = 1.-low[solved]/p[solved]
    m[solved] = c[solved]/p[solved]-1.
    width = peak+trough
    if np.any(width[valid]<-1e-9) or (np.abs(m[solved])>10).any():
        raise ValueError("Infeasible price bounds")
    tol = np.where(solved,np.minimum(.0025,.5/p),.001)+1e-12
    held_up = np.where(solved,high==c,top==0)
    held_lo = np.where(solved,low==c,bottom==0)
    stats = dict(n=len(g),breadth=breadth,known=int(known.sum()),valid=int(valid.sum()),
                 resolved=int(solved.sum()),flat=int((flat&valid).sum()),conflicts=int(conflict.sum()),
                 median_range=np.median(width[valid]),max_error=case_error[solved].max())
    events = np.zeros(len(x),dtype=np.int8)
    for name,threshold in NOMINAL.items():
        up = valid&(abs(peak-threshold)<=tol)
        dn = valid&(abs(trough-threshold)<=tol)
        for side,at,held,give in (("u",up,held_up,peak-m),("d",dn,held_lo,trough+m)):
            key = name+"_"+side
            stats[key+"_n"] = int(at.sum())
            stats[key+"_k"] = int((at&held).sum())
            stats[key+"_flat"] = int((at&flat).sum())
            stats[key+"_grid"] = int((at&solved).sum())
            stats[key+"_grid_k"] = int((at&held&solved).sum())
            if name=="p10":
                stats[key+"_continuous"] = np.clip(1.-give[at]/threshold,0,1).sum()
        if name=="p10":
            stats["both"] = int((up&dn).sum())
            events[up&(~dn)&held_up] = 1
            events[up&(~dn)&~held_up] = 2
            events[dn&(~up)&held_lo] = 3
            events[dn&(~up)&~held_lo] = 4
            controls = valid&(peak<threshold-tol)&(trough<threshold-tol)
    def expand(a):
        v = np.zeros(len(g),dtype=a.dtype)
        v[keep] = a
        return v
    vectors = dict(case=expand(events),control=expand(controls),move=expand(m),
                   turnover=percentage(t),size=percentage(size))
    if (vectors["control"]&(vectors["case"]!=0)).any():
        raise AssertionError("A touched stock cannot be its own control")
    return stats,vectors


def load(split="Train"):
    if split!="Train":
        raise ValueError("No other split is available in this experiment")
    pa.set_cpu_count(2)
    pa.set_io_thread_count(1)
    low,high,expected = 0,249,794935
    def parquet(path,cols):
        return pq.read_table(path,columns=cols,use_threads=False).to_pandas(use_threads=False)
    raw = parquet(split+".parquet",KEYS+RAW+["label"])
    raw = raw.sort_values(["date_enc","Stk_enc"]).reset_index(drop=True)
    if len(raw)!=expected or raw.sample_id.duplicated().any() or raw.duplicated(["date_enc","Stk_enc"]).any():
        raise ValueError("Unexpected panel coverage")
    source = parquet(f"outputs/v19/{split}_node.parquet",KEYS+GRID)
    for k in KEYS:
        np.testing.assert_array_equal(source[k],raw[k])
    raw[GRID] = source[GRID]
    del source
    y = raw.pop("label").to_numpy()
    d = raw.date_enc.to_numpy()
    if not np.isin(y,[0,1]).all():
        raise ValueError("Invalid historical targets")
    np.testing.assert_array_equal(np.unique(d),np.arange(low,high+1))
    rows,stocks = [],[]
    for day,ix in raw.groupby("date_enc",sort=True).indices.items():
        visible = raw.iloc[ix][COLUMNS]
        daily,signals = snapshot(visible)
        if day==low:
            shuffled = visible.sample(frac=1,random_state=SEED)
            again,nodes = snapshot(shuffled)
            np.testing.assert_allclose(list(daily.values()),list(again.values()),rtol=0,atol=1e-10)
            np.testing.assert_array_equal(nodes["case"][np.argsort(shuffled.index)],signals["case"])
        rows.append(dict(date_enc=int(day),**daily,positives=int(y[ix].sum()),rate=y[ix].mean()))
        stocks.append(signals)
    summary = pd.DataFrame(rows).set_index("date_enc")
    panel = {k:np.concatenate([x[k] for x in stocks]) for k in stocks[0]}
    panel.update(date=d,label=y)
    CACHE.mkdir(exist_ok=True,parents=True)
    save(summary,split+"_events.csv",index=True)
    np.savez_compressed(CACHE/(split+"_events.npz"),**panel)
    return summary,panel
