"""Post-screen diagnostic of the fixed-step 80 cross-date pairs. No model fitting."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import amplitude_v32 as a
import dispersion_v12 as dm
import evaluate_v32 as review
import inference_v32 as interface
import market_evaluation as ev
from review_v24 import SHIFTS, sha

SEED, REPS, TAKE = 2026123201, 2000, 80


def samples(rng,total):
    return np.stack([rng.choice(total,size=TAKE,replace=False) for _ in range(REPS)])


def decompose(delta,weight):
    if delta.shape!=(50,50) or weight.shape!=delta.shape or np.any(weight<=0):
        raise ValueError("One complete 50-day block with positive pair counts is required")
    np.testing.assert_array_equal(delta.diagonal(),0)
    i,j = np.triu_indices(50,12)
    d = delta[i,j]+delta[j,i]
    w = weight[i,j]+weight[j,i]
    fixed = (j-i)%12==0
    assert len(i)==741 and fixed.sum()==TAKE
    phases = []
    for k in range(12):
        subset = fixed & (i%12==k)
        days = np.arange(k,50,12)
        same = weight.diagonal()[days].sum()
        cross = w[subset].sum()
        gain = d[subset].sum()
        # Independent validation using the full directional rectangular submatrix.
        ix = np.ix_(days,days)
        np.testing.assert_allclose(gain,delta[ix].sum(),rtol=0,atol=0)
        np.testing.assert_allclose(cross+same,weight[ix].sum(),rtol=0,atol=0)
        phases.append(dict(phase=k,n_days=len(days),date_pairs=int(subset.sum()),same_pairs=int(same),
                           cross_pairs=int(cross),numerator=gain,
                           without_same=gain/cross,with_same=gain/(cross+same)))
    table = pd.DataFrame(phases)
    w0 = d[fixed].sum()/w[fixed].sum()
    w1 = d[fixed].sum()/(w[fixed].sum()+weight.trace())
    e0,e1 = table.without_same.mean(),table.with_same.mean()
    table["weight_cross"] = table.cross_pairs/table.cross_pairs.sum()
    all_pairs = table.cross_pairs+table.same_pairs
    table["weight_all"] = all_pairs/all_pairs.sum()
    table["same_effect"] = table.with_same*table.weight_all-table.without_same*table.weight_cross
    table["equal_effect"] = (1/12-table.weight_all)*table.with_same
    np.testing.assert_allclose([table.same_effect.sum(),table.equal_effect.sum()],
                               [w1-w0,e1-w1],atol=1e-14,rtol=0)
    values = dict(far_all=d.sum()/w.sum(),fixed_cross_weighted=w0,fixed_all_weighted=w1,
                  fixed_cross_equal=e0,fixed_all_equal=e1,add_same=w1-w0,equalize=e1-w1,
                  equalize_first=e0-w0,add_same_second=e1-e0,total_adjustment=e1-w0,
                  selected_pairs=int(fixed.sum()),available_pairs=len(i),n_same=int(weight.trace()),
                  n_cross=int(w[fixed].sum()),numerator=d[fixed].sum(),
                  same_fraction=weight.trace()/(w[fixed].sum()+weight.trace()),
                  positive_phases=int((table.with_same>0).sum()))
    return values,table,(i,j,d,w)


def compare(rng,arrays,actual):
    i,j,d,w = arrays
    draws = samples(rng,len(i))
    if np.any(np.diff(np.sort(draws,axis=1),axis=1)<=0):
        raise AssertionError("A random sample contains a repeated pair")
    numerator = d[draws].sum(axis=1)
    denominator = w[draws].sum(axis=1)
    auc = numerator/denominator
    coverage = np.zeros((len(auc),50),dtype=np.int16)
    for idx in (i,j):
        np.add.at(coverage,(np.arange(len(auc))[:,None],idx[draws]),1)
    np.testing.assert_array_equal(coverage.sum(axis=1),2*TAKE)
    cutoff = actual["fixed_cross_weighted"]
    lt,eq = int((auc<cutoff).sum()),int((auc==cutoff).sum())
    pct = (lt+.5*eq)/REPS
    quant = np.quantile(auc,[.05,.25,.5,.75,.95])
    info = dict(percentile_0_100=100*pct,below=lt,tied=eq,above=REPS-lt-eq,
                mean=auc.mean(),positive=np.mean(auc>0),mean_days=(coverage>0).sum(axis=1).mean(),
                **dict(zip(["q05","q25","q50","q75","q95"],quant,strict=True)))
    rows = pd.DataFrame(dict(draw=np.arange(REPS),gain=auc,numerator=numerator,
                             denominator=denominator,covered_days=(coverage>0).sum(axis=1),
                             max_pairs_one_day=coverage.max(axis=1)))
    return info,rows,draws


def diagnostic():
    locked = interface.locked()
    if locked["validation"] or locked["train_pass"]:
        raise ValueError("Expected the original Train-only negative decision")
    daily = pd.read_csv(a.ROOT/"daily.csv")
    folds = pd.read_csv(a.ROOT/"folds.csv")
    keys = pd.read_parquet("Train.parquet",columns=a.KEYS+["label"],use_threads=False)
    keys = keys.sort_values(a.KEYS[:2]).reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    rows,phases,null,indices = [],[],[],{}
    for period in SHIFTS:
        dates,y,base = review.chronology(period,keys)
        obs = daily.loc[daily.period==period].set_index("date_enc")
        ref = folds.loc[(folds.period==period)&(folds.model==review.MAIN)].iloc[0]
        days,count = np.unique(dates,return_counts=True)
        np.testing.assert_array_equal(days,obs.index)
        offsets = np.r_[0,count.cumsum()]
        p = np.bincount(dates-days[0],weights=y)
        pair = np.outer(p,count-p)
        original = ev.compare_matrix(y,base,offsets)
        shifted = base+obs["shift"].to_numpy()[dates-days[0]]
        delta = ev.compare_matrix(y,shifted,offsets)-original
        actual,table,arrays = decompose(delta,pair)
        np.testing.assert_allclose([actual["far_all"],actual["fixed_all_equal"],delta.sum()/pair.sum()],
                                   [ref.gain_far,ref.gain_sparse12,ref.gain_pooled],rtol=0,atol=1e-9)
        info,random,draws = compare(rng,arrays,actual)
        indices[period] = draws.astype(np.int16)
        rows.append(dict(period=period,**actual,**info))
        phases.append(table.assign(period=period))
        null.append(random.assign(period=period))
    cache = a.CACHE/"pairs_80.npz"
    np.savez_compressed(cache,**indices)
    summary = pd.DataFrame(rows)
    results = {}
    for name,frame in [("structure.csv",summary),("structure_phases.csv",pd.concat(phases)),
                       ("structure_draws.csv",pd.concat(null))]:
        path = a.ROOT/name
        frame.to_csv(path,index=False,float_format="%.12f",lineterminator="\n")
        results[name] = sha(path)
    dm.save_json(a.ROOT/"structure_record.json",dict(seed=SEED,repeats=REPS,pairs_per_group=TAKE,
                 reference=locked["lock_sha256"],locked_daily=locked["table_sha256"]["daily.csv"],
                 code_sha256=sha(__file__),design_sha256=sha(a.ROOT/"structure_protocol.md"),
                 draws_sha256=sha(cache),tables=results))
    print(summary[["period","far_all","fixed_cross_weighted","fixed_all_weighted",
                   "fixed_all_equal","add_same","equalize","mean","q05","q50","q95",
                   "percentile_0_100","positive"]].round(8).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=2):
        diagnostic()
