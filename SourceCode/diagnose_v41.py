"""V41 post-hoc decomposition. No model selection or official validation."""
from itertools import combinations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import evaluate_v41 as v
import graph_v41 as g
from market_evaluation import block_metrics, draws, quadratic


def conditions(stats,ctrl):
    data = stats.loc[stats.layer=="analyst"].set_index("date_enc")
    today = (data.moran-data.moran_null).to_numpy()
    flags = {"excess_sync":today,"breadth":ctrl[:,0],"persistence":ctrl[:,6]}
    out = []
    for name,signal in flags.items():
        split = np.zeros(len(signal),dtype=bool)
        for tag in v.MAIN:
            origin,first,last = v.PERIODS[tag]
            cut = {"excess_sync":np.median(signal[:origin-1]),"breadth":.5,"persistence":0.}[name]
            split[first:last+1] = signal[first:last+1]>cut
        for period in [*v.MAIN,"rolling"]:
            first,last = (100,249) if period=="rolling" else v.PERIODS[period][1:]
            seg = data.loc[first:last]
            high = split[first:last+1]
            effect = (seg.lag-seg.lag_null).to_numpy()
            q = draws(len(seg))
            ok = ((q@high)>0)&((q@(~high))>0)
            q = q[ok]
            dist = (q@(effect*high))/(q@high) - (q@(effect*~high))/(q@(~high))
            lo,hi = np.quantile(dist,[.025,.975])
            out.append(dict(split=name,period=period,n_high=high.sum(),n_low=(~high).sum(),
                            high=effect[high].mean(),low=effect[~high].mean(),
                            difference=effect[high].mean()-effect[~high].mean(),ci_lo=lo,ci_hi=hi))
    return pd.DataFrame(out)


def decompose(keys,ctrl,graph):
    groups = pd.read_csv(g.OUT/"degree.csv")
    by_degree = graph.copy()
    for j,layer in enumerate(g.LAYERS):
        frame = groups[groups.layer==layer]
        np.testing.assert_array_equal(frame.date_enc,np.arange(250))
        m = frame[["real",*(f"rep{k}" for k in range(1,g.REPS+1))]].to_numpy()
        by_degree[:,1+3*j] = m
        by_degree[:,2+3*j] = m*(ctrl[:,0:1]-.5)
    sync = v.MARKET["sync"]
    np.testing.assert_allclose(graph[:,sync,0],by_degree[:,sync,0],rtol=0,atol=1e-12)
    candidates = {"sync":graph[:,sync,0], "analyst_only":graph[:,[1,2],0],
                  "holder_only":graph[:,[4,5],0],
                  "excess":graph[:,sync,0]-graph[:,sync,1:].mean(axis=-1),
                  "degree_excess":graph[:,sync,0]-by_degree[:,sync,1:].mean(axis=-1)}
    for r in range(1,g.REPS+1):
        candidates[f"null{r}"] = by_degree[:,sync,r]
    rates = keys.groupby("date_enc").label.mean().to_numpy()
    four = np.array(list(combinations(range(17),4))) + 11*np.arange(4)
    assert four.shape==(2380,4) and np.diff(four,axis=1).min()>=12
    mask = np.zeros((len(four),50))
    mask[np.arange(len(four))[:,None],four] = 1
    indices = np.arange(50)
    far = np.abs(indices[:,None]-indices[None,:])>=12
    loo = 1-np.eye(50)
    rows = []
    for period in v.MAIN:
        origin,first,last = v.PERIODS[period]
        d,y,base = v.aligned(period,origin,first,last,keys)
        metrics,ref,denom,*_ = block_metrics(y,d,base)
        for name,inputs in candidates.items():
            shift = v.correction(ctrl,inputs,rates,origin,np.arange(first,last+1))
            stats,wins,*_ = block_metrics(y,d,base+shift[d-first])
            delta = wins-ref
            values = quadratic(mask,delta)/quadratic(mask,denom)
            drop = quadratic(loo,delta)/quadratic(loo,denom)
            rows.append(dict(period=period,model=name,pooled=stats["pooled"]-metrics["pooled"],
                             fixed=stats["sparse12"]-metrics["sparse12"],
                             far=delta[far].sum()/denom[far].sum(),
                             four=values.mean(),wins4=np.mean(values>0),loss4=np.mean(values<0),
                             med4=np.median(values),q05=np.quantile(values,.05),q95=np.quantile(values,.95),
                             min_drop=drop.min(),max_drop=drop.max()))
    return pd.DataFrame(rows)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        k,c,z,_,s = v.read(False)
        flags = conditions(s,c)
        v.save(flags,"conditions")
        print(flags.to_string(index=False),flush=True)
        stress = decompose(k,c,z)
        v.save(stress,"stress")
        combined = stress.drop(columns="period").groupby("model").mean()
        print(stress.loc[stress.model=="sync"].to_string(index=False))
        print(combined[~combined.index.str.startswith("null")].to_string())
        print("Degree placebos beaten")
        print((combined.loc[combined.index.str.startswith("null")]<combined.loc["sync"]).sum())
