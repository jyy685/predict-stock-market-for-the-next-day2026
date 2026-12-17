"""未改变预测的事后诊断。"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from calibrate_v34 import SEED, OUT, TRAIN
from stock_v28 import historical
from market_evaluation import block_metrics
from dispersion_v12 import bootstrap_counts


def pressure(days):
    rows = []
    windows = [(i,i+49) for i in range(0,250,50)]+[(0,249),(100,249)]
    for a,b in windows:
        g = days.loc[a:b]
        draws = bootstrap_counts(len(g),SEED+4000+a+b,reps=3000)
        stats = dict(first=a,last=b,days=len(g),used=int(g.used.sum()),all4=int(g.used_all4.sum()),
                     n=int(g.n.sum()),coverage=g.used.sum()/g.n.sum(),raw_A_weight_rho=g.adj_raw_rho.mean(),
                     raw_A_daily_rho=spearmanr(g.A,g.raw).statistic)
        gap = g.raw-g.A
        stats.update(raw_above_A=(gap>0).sum(),gap_mean=gap.mean(),gap_min=gap.min(),gap_max=gap.max())
        stats["gap_lo"],stats["gap_hi"] = np.quantile(draws@gap.to_numpy()/len(g),[.025,.975])
        for name in ["A","J","raw","all4","momentum"]:
            stats[name+"_mean"] = g[name].mean()
            stats[name+"_rho"] = spearmanr(g[name],g.rate).statistic
            stats[name+"_lo"],stats[name+"_hi"] = np.quantile(draws@g[name].to_numpy()/len(g),[.025,.975])
        rows.append(stats)
    return pd.DataFrame(rows)


def coverage_scope(days,shifts,dates,y):
    """Post hoc attribution with fixed predictions. No new forecast or refit."""
    rows = []
    for key,(origin,a,b) in TRAIN.items():
        historical_coverage = days.loc[:origin-2,"complete"]
        lo,hi = historical_coverage.min(),historical_coverage.max()
        detail = shifts[shifts.period==key]
        inside = detail.complete.between(lo,hi).to_numpy()
        block = historical(key,dict(date=dates,label=y))
        base,d,truth = block["base"],block["date"],block["label"]
        _,old,pairs,_,_ = block_metrics(truth,d,base)
        pair_ok = np.outer(inside,inside)
        for tag in ("A","J"):
            shift = detail["change_"+tag].to_numpy()
            _,new,_,_,_ = block_metrics(truth,d,base+shift[d-a])
            diff = new-old
            rows.append(dict(period=key,model=tag,lo=lo,hi=hi,days=b-a+1,
                             outside_days=int((~inside).sum()),
                             first_outside=detail.date_enc[~inside].min(),
                             last_outside=detail.date_enc[~inside].max(),
                             inside_delta=diff[pair_ok].sum()/pairs[pair_ok].sum() if inside.any() else np.nan,
                             inside_contribution=diff[pair_ok].sum()/pairs.sum(),
                             outside_contribution=diff[~pair_ok].sum()/pairs.sum(),
                             delta=diff.sum()/pairs.sum()))
    return pd.DataFrame(rows)


def sensitivity(days):
    data = pd.read_csv(OUT/"zero_sensitivity.csv",float_precision="round_trip")
    rows = []
    for k,g in data.groupby("bound",sort=False):
        g = g.set_index("date_enc")
        np.testing.assert_array_equal(g.index,days.index)
        row = dict(bound=k,days=len(g),max_coverage_change=abs(g.used-days.used).max())
        for field in ("A","J","momentum"):
            delta = abs(g[field]-days[field])
            row[field+"_rho"] = spearmanr(g[field],days[field]).statistic
            row[field+"_median_error"] = delta.median()
            row[field+"_max_error"] = delta.max()
        rows.append(row)
    return pd.DataFrame(rows)
