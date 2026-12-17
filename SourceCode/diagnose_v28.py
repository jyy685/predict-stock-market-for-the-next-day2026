"""仅分解已锁定的主方案。所有函数都不改变预设决策。"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from events_v28 import ROLL, SEED, NOMINAL
from dispersion_v12 import bootstrap_counts


def coverage(days):
    rows = []
    for level,threshold in NOMINAL.items():
        for side in ("u","d"):
            prefix = level+"_"+side+"_"
            n,k,g,t,flat = [days[prefix+c].to_numpy() for c in ("n","k","grid","grid_k","flat")]
            def ratio(x,y):
                return x/y if y else np.nan
            rows.append(dict(level=threshold,side=side,n=n.sum(),kept=k.sum(),fraction=ratio(k.sum(),n.sum()),
                             days=(n>0).sum(),kept_days=(k>0).sum(),
                             median=np.median(n),max=n.max(),grid=g.sum(),grid_kept=t.sum(),
                             fallback=n.sum()-g.sum(),fallback_kept=k.sum()-t.sum(),flat=flat.sum(),
                             grid_fraction=ratio(t.sum(),g.sum()),
                             fallback_fraction=ratio(k.sum()-t.sum(),n.sum()-g.sum())))
    return pd.DataFrame(rows)


def support(records):
    pieces = []
    for category,g in records.groupby("category",sort=False):
        for col in ("signed","by_control","signed_balanced"):
            valid = g[col].notna()
            point,draws = [],[]
            for i,key in enumerate(ROLL):
                z = g[g.period==key]
                boot = bootstrap_counts(len(z),SEED+300+i,reps=3000)
                den = boot@z[col].notna().astype(float).to_numpy()
                draw = np.divide(boot@z[col].fillna(0).to_numpy(),den,
                                 out=np.full(len(boot),np.nan),where=den>0)
                draws.append(draw)
                point.append(z[col].mean())
            avg = np.mean(draws,axis=0)
            # With very thin common support it is inappropriate to display
            # quantiles of a heavily selected subset of successful draws.
            lo,hi = (np.nanquantile(avg,[.025,.975]) if np.isfinite(avg).mean()>=.95
                     else (np.nan,np.nan))
            pieces.append(dict(category=category,scope=col,days=valid.sum(),
                               total_on_supported_days=g.loc[valid,"total"].sum(),pairs=g.loc[valid,"pairs"].sum(),
                               controls=g.loc[valid,"controls"].sum(),max_reuse=g.loc[valid,"max_reuse"].max(),
                               first=point[0],second=point[1],third=point[2],mean=np.mean(point),
                               lo=lo,hi=hi,defined=int(np.isfinite(avg).sum())))
    return pd.DataFrame(pieces)


def pair_split(key,detail,old,new,pairs):
    """Decompose the same pooled increment by date distance and fitted market state."""
    cell,rate,s,market = [detail[k].to_numpy() for k in ("cell","rate","score_retention","market")]
    distance = abs(np.subtract.outer(np.arange(len(detail)),np.arange(len(detail))))
    same = cell[:,None]==cell[None,:]
    all_dates = distance>0
    masks = dict(all_cross=all_dates,near=(distance<12)&all_dates,long=distance>=12,
                 matched=same&all_dates,other=(~same)&all_dates,
                 matched_near=same&(distance<12)&all_dates,matched_long=same&(distance>=12))
    weights = abs(np.subtract.outer(rate,rate))
    rows = []
    for name,mask in masks.items():
        count = int(mask.sum()/2)
        part = (new-old)[mask].sum()
        info = dict(period=key,partition=name,date_pairs=count,pair_weight=pairs[mask].sum()/pairs.sum(),
                    contribution=part/pairs.sum(),delta=part/pairs[mask].sum() if count else np.nan)
        for col,signal in (("retention",s),("V21mean",market)):
            margin = np.subtract.outer(signal,signal)*np.subtract.outer(rate,rate)
            hit = (margin>0)+.5*(margin==0)
            info[col+"_hit"] = hit[mask].mean() if count else np.nan
            info[col+"_weighted"] = np.average(hit[mask],weights=weights[mask]) if count else np.nan
        rows.append(info)
    np.testing.assert_allclose(rows[1]["contribution"]+rows[2]["contribution"],
                               (new-old).sum()/pairs.sum(),atol=1.e-12,rtol=0)
    np.testing.assert_allclose(rows[3]["contribution"]+rows[4]["contribution"],
                               (new-old).sum()/pairs.sum(),atol=1.e-12,rtol=0)
    return rows


def partitions(frame):
    rolling = frame[frame.period.isin(ROLL)]
    agg = rolling.groupby("partition",sort=False).mean(numeric_only=True)
    agg.date_pairs = rolling.groupby("partition").date_pairs.sum()
    agg = agg.reset_index().assign(period="rolling")
    return pd.concat([frame,agg],ignore_index=True)


def state_links(trace):
    rows = []
    for key,data in trace.groupby("period",sort=False):
        for col in ("score_count","score_global","score_retention","u_residual","d_residual"):
            x = data[col]
            rows.append(dict(period=key,signal=col,
                             **{name:spearmanr(x,data[name]).statistic
                                for name in ("breadth","median_range","market","rate")}))
    df = pd.DataFrame(rows)
    agg = (df[df.period.isin(ROLL)].groupby("signal",sort=False).mean(numeric_only=True)
           .reset_index().assign(period="rolling"))
    return pd.concat([df,agg],ignore_index=True)
