"""Post-hoc V41 estimate after exact centering in local degree blocks."""
from itertools import combinations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import evaluate_v41 as v
import graph_v41 as g
from market_evaluation import block_metrics, quadratic, paired_tests


def run():
    degree = pd.read_csv(g.OUT/"degree.csv")
    keys,ctrl,_,_,_ = v.read(False)
    parts = []
    for layer in g.LAYERS:
        frame = degree[degree.layer==layer]
        np.testing.assert_array_equal(frame.date_enc,np.arange(250))
        arr = frame[["real",*(f"rep{r}" for r in range(1,g.REPS+1))]].to_numpy()
        signal = arr-frame.expected.to_numpy()[:,None]
        parts.extend([signal,signal*(ctrl[:,0:1]-.5)])
        print(layer,"actual minus expectation",signal[:,0].mean(),"placebo means",
              signal[:,1:].mean(axis=0).min(),signal[:,1:].mean(axis=0).max())
    inputs = np.stack(parts,axis=1)
    truth = keys.groupby("date_enc").label.mean().to_numpy()
    rows,intervals = [],[]
    four = np.array(list(combinations(range(17),4)))+11*np.arange(4)
    mask = np.zeros((len(four),50))
    mask[np.arange(len(four))[:,None],four] = 1.
    for period in v.MAIN+v.ALT+["frozen"]:
        origin,first,last = v.PERIODS[period]
        d,y,base = v.aligned(period,origin,first,last,keys)
        days = np.arange(first,last+1)
        far = np.abs(days[:,None]-days[None,:])>=12
        stats0,w0,pairs,_,daily = block_metrics(y,d,base)
        for r in range(g.REPS+1 if period in v.MAIN else 1):
            shift = v.correction(ctrl,inputs[:,:,r],truth,origin,days)
            pred = base+shift[d-first]
            stats,w,*_,newdaily = block_metrics(y,d,pred)
            np.testing.assert_allclose(daily,newdaily,atol=1e-12,rtol=0)
            delta = w-w0
            rec = dict(period=period,shuffle=r,d_pooled=stats["pooled"]-stats0["pooled"],
                       d_fixed=stats["sparse12"]-stats0["sparse12"],
                       d_far=delta[far].sum()/pairs[far].sum())
            if len(days)==50:
                values = quadratic(mask,delta)/quadratic(mask,pairs)
                rec.update(d_four=values.mean(),fraction_positive=(values>0).mean())
            if r==0:
                checks,sim = paired_tests({"base":w0,"exact":w},pairs,origin)
                if period in v.MAIN:
                    intervals.append(sim["exact"])
                rec.update(worst_loo=checks["exact"]["loo_min"])
            rows.append(rec)
    res = pd.DataFrame(rows)
    v.save(res,"exact")
    print(res.loc[res.shuffle==0].to_string(index=False))
    summary = res[res.period.isin(v.MAIN)].drop(columns="period").groupby("shuffle").mean()
    print("Average",summary.iloc[0].to_dict())
    print("beats",(summary.iloc[1:]<summary.iloc[0]).sum().to_dict())
    interval = np.quantile(np.mean(intervals,axis=0),[.025,.975])
    print("paired CI",interval)
    v.save([{**summary.iloc[0].to_dict(),"ci_low":interval[0],"ci_high":interval[1],
             "beat_pooled":(summary.d_pooled.iloc[1:]<summary.d_pooled.iloc[0]).sum(),
             "beat_fixed":(summary.d_fixed.iloc[1:]<summary.d_fixed.iloc[0]).sum()}],"exact_summary")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
