"""Date-block uncertainty for agreement contrasts. No thresholds are learned here."""
import numpy as np
import pandas as pd

from features_v22 import SEED,ROLL,OFFSET
from dispersion_v12 import bootstrap_counts


def contrast(g, weights, name, group):
    a = g[group].to_numpy(float)
    rows = []
    m1,m0 = weights@a,weights@(1-a)
    valid = (m1>0)&(m0>0)
    for variable in ("continued","signed_next","excess_hit"):
        x = g[variable].to_numpy(float)
        first = x[a==1]
        second = x[a==0]
        if not len(first) or not len(second):
            rows.append(dict(period=name,signal=group,outcome=variable,n1=len(first),n0=len(second),
                             valid_draws=0))
            continue
        draws = (weights[valid]@(a*x))/m1[valid]-(weights[valid]@((1-a)*x))/m0[valid]
        rows.append(dict(period=name,signal=group,outcome=variable,n1=len(first),n0=len(second),
                         first=first.mean(),second=second.mean(),gap=first.mean()-second.mean(),
                         low=np.quantile(draws,.025),high=np.quantile(draws,.975),
                         valid_draws=len(draws)))
    return rows


def uncertainty(daily):
    rows = []
    data,mask = {},{}
    for i,(key,frame) in enumerate(daily.groupby("period",sort=False)):
        data[key] = frame
        mask[key] = bootstrap_counts(len(frame),SEED+100+i,reps=3000)
    for label,panels in (("rolling",ROLL),("offset",OFFSET)):
        if all(k in data for k in panels):
            data[label] = pd.concat([data[k] for k in panels],ignore_index=True)
            mask[label] = np.column_stack([mask[k] for k in panels])
    for key,g in data.items():
        for field in ("price_agrees","turn_agrees","price_turn_same"):
            rows.extend(contrast(g,mask[key],key,field))
    return pd.DataFrame(rows)
