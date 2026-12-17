"""V43: same-day diagnostics and daily sufficient statistics for time-safe ridge."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from local_v43 import LAYERS, REPS, OUT, CACHE


def design(ctrl,delta,usable):
    # Each permutation has its own supported set. Project only on supported stocks.
    direction = ctrl[:,1]
    recent,early = delta[...,0],delta[...,1]
    level = (recent+3*early)/4
    raw = np.stack([level,recent-early],axis=-1)*direction[:,None,None,None]
    x = np.zeros_like(raw)
    for j in range(raw.shape[1]):
        for k in range(3):
            ok = (usable[:,j,k]>0)&(direction!=0)
            if ok.sum()<=ctrl.shape[1]:
                continue
            c = ctrl[ok]
            z = raw[ok,j,k]
            z -= c@np.linalg.lstsq(c,z,rcond=1e-10)[0]
            # Unit population SD with unsupported rows held at zero.
            z /= np.sqrt(np.square(z).sum(axis=0)/len(ctrl)).clip(1e-9)
            x[ok,j,k] = z
    x = x.transpose(0,1,3,2).reshape(len(ctrl),len(delta[0]),6)
    assert np.isfinite(x).all() and np.abs(x.mean(axis=0)).max()<1e-7
    return x


def tail_gap(score, valid, success):
    """Difference between top and bottom fifths with fractional boundary ties."""
    def top(z):
        z = np.where(valid,z,-np.inf)
        k = np.maximum(valid.sum(axis=0)//5,1)
        cut = np.sort(z,axis=0)[-k,np.arange(z.shape[1])]
        mask = z>cut
        tied = z==cut
        wt = mask+tied*((k-mask.sum(axis=0))/tied.sum(axis=0))
        return (success@wt)/k
    assert valid.sum(axis=0).min()>=5
    return top(score)-top(-score)


def diagnostics(t,ctrl,delta,usable,market,y):
    direction = ctrl[:,1]
    level = (delta[...,0]+3*delta[...,1])/4
    values = {}
    for d in [-1,1]:
        take = direction==d
        success = (y[take]==(d==1)).astype(float)
        forecast = np.sign(market[take,None,None]+level[take])
        vals = dict(trend=success.mean(),market=.5+np.mean((success-.5)*np.sign(market[take])),
                    switch=.5+np.mean((success-.5)[:,None,None]*forecast,axis=0),
                    changed=np.mean(forecast!=np.sign(market[take,None,None]),axis=0))
        valid = (usable[take]>0).reshape(len(success),-1)
        for key,source in zip(("gap","recent_gap","early_gap"),(level,delta[...,0],delta[...,1])):
            gap = tail_gap(source[take].reshape(valid.shape),valid,success)
            vals[key] = gap.reshape(forecast.shape[1:])
        for k,v in vals.items():
            values[k] = values.get(k,0.)+.5*v
        values["gap_up" if d==1 else "gap_not_up"] = vals["gap"]
    return [dict(date_enc=t,layer=name,shuffle=j,
                 **{k:(v if np.isscalar(v) else v[j,l]) for k,v in values.items()})
            for l,name in enumerate(LAYERS) for j in range(level.shape[1])]


def chunk(args):
    split,days = args
    source = pq.ParquetFile(split+".parquet")
    rows = []
    with threadpool_limits(limits=1):
        for t in days:
            data = source.read_row_group(t if split=="Train" else t-250,
                                         columns=["Stk_enc","date_enc","label","up_lag0"],
                                         use_threads=False).to_pandas().sort_values("Stk_enc")
            assert (data.date_enc==t).all() and data.label.isin([0,1]).all()
            with np.load(CACHE/f"day{t}.npz") as day:
                np.testing.assert_array_equal(day["stk"],data.Stk_enc)
                ctrl = day["control"]
                np.testing.assert_array_equal(ctrl[:,1],np.where(data.up_lag0<0,0,2*data.up_lag0-1))
                delta = day["delta"].astype(float)
                usable = day["usable"]
                market = day["market"]
            x = design(ctrl,delta,usable)
            y = data.label.to_numpy(float)
            xt = x.transpose(1,2,0).copy()
            moments = (dict(xx=xt@xt.transpose(0,2,1)/len(y),xy=(xt@(y-y.mean()))/len(y))
                       if split=="Train" else {})
            np.savez(CACHE/f"x{t}.npz",x=x.astype(np.float32),stk=data.Stk_enc.to_numpy(),
                     **moments)
            rows.extend(diagnostics(t,ctrl,delta,usable,market,y))
    return rows


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--validation",action="store_true")
    ap.add_argument("--workers",type=int,default=4)
    args = ap.parse_args()
    split = "Validation" if args.validation else "Train"
    if args.validation:
        assert pd.read_csv(OUT/"summary.csv").passed.any()
    days = list(range(250,275) if args.validation else range(250))
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for item in pool.map(chunk,[(split,days[i:i+5]) for i in range(0,len(days),5)]):
            rows.extend(item)
            if len(rows)%((REPS+1)*3*25)==0:
                print(split,len(rows)//((REPS+1)*3),flush=True)
    df = pd.DataFrame(rows)
    assert len(df)==len(days)*3*(REPS+1)
    df.to_csv(OUT/f"diagnostics_{split}.csv",index=False,float_format="%.12g",lineterminator="\n")
