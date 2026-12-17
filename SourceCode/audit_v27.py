"""Post-fit explanation only. Attribute forecast differences without training new models."""
import numpy as np
import pandas as pd
import pyarrow as pa
from threadpoolctl import threadpool_limits

import evaluate_v27 as review
import market_evaluation as ev
import ordinal_v27 as ordinal
import targets_v27 as tx


NAMES = [review.BASE,review.MAIN,"binary20","shuffle20","raw20"]


def orthogonal(stock, benchmark):
    """Return the component of the daily standard score orthogonal to the baseline."""
    z = (stock-stock.mean())/stock.std()
    base = (benchmark-benchmark.mean())/benchmark.std()
    r = z - base*np.mean(base*z)
    return r/max(r.std(),1e-12)


def pair_effects(pred, dates, y, period):
    unique, ids, n = np.unique(dates,return_inverse=True,return_counts=True)
    edges = np.r_[0,n.cumsum()]
    pos = np.bincount(ids,weights=y)
    pairs = np.outer(pos,n-pos)
    mean = np.bincount(ids,weights=pred[review.BASE])/n
    correct = ((mean>0)==(pos/n>.5)).astype(int)
    group = correct[:,None]+correct[None,:]
    results, comparisons = [], []
    for name in NAMES:
        wins = ev.compare_matrix(y,pred[name],edges)
        if name==review.BASE:
            base = wins
            continue
        delta = wins-base
        for count,kind in enumerate(("miss_miss","mixed","hit_hit")):
            mask = group==count
            num = pairs[mask].sum()
            gain = delta[mask].sum()
            results.append(dict(period=period,model=name,group=kind,share=num/pairs.sum(),
                                contribution=gain/pairs.sum(),within=gain/num if num else np.nan))
    for day, first, last, hit in zip(unique,edges[:-1],edges[1:],correct,strict=True):
        block = slice(first,last)
        original = pred[review.BASE][block]
        x = orthogonal(pred[review.MAIN][block],original)
        for alternative in NAMES[2:]:
            y_stock = orthogonal(pred[alternative][block],original)
            comparisons.append(dict(period=period,date_enc=day,comparison=alternative,hit=hit,
                                    partial_correlation=np.mean(x*y_stock)))
    return results, comparisons


def run():
    truth = review.history(True)
    effects, corrs = [],[]
    for period in [*review.ROLLING,"frozen",*review.OFFSETS,"validation"]:
        p,d,y,_,_ = review.archive(period,truth,NAMES)
        contribution, timing = pair_effects(p,d,y,period)
        effects.extend(contribution)
        corrs.extend(timing)
    df = pd.DataFrame(effects)
    partial = pd.DataFrame(corrs)
    for group,names in [("rolling",review.ROLLING),("offset",review.OFFSETS)]:
        avg = df[df.period.isin(names)].groupby(["model","group"],sort=False)[["share","contribution"]].mean()
        section = avg.reset_index().assign(period=group,within=np.nan)
        df = pd.concat([df,section],ignore_index=True)
        partial = pd.concat([partial,partial[partial.period.isin(names)].assign(period=group)],ignore_index=True)
    compared = partial.groupby(["period","comparison"],sort=False).partial_correlation.agg(["mean","median","std"])
    list_source = [pd.read_csv(tx.OUT/f"{tag}_folds.csv",dtype={"period":str}) for tag in ("main","diagnostic")]
    kept = df[~df.period.isin(["rolling","offset"])].groupby(["period","model"]).contribution.sum()
    expected = pd.concat(list_source).set_index(["period","model"]).delta_pooled
    np.testing.assert_allclose(kept,expected.loc[kept.index],atol=6e-11,rtol=0.)
    tx.save(df,"direction_pairs.csv")
    tx.save(compared.reset_index(),"partial_correlation.csv")
    print(df[(df.period=="rolling")&df.model.isin([review.MAIN,"binary20"])].to_string(index=False))


if __name__=="__main__":
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    with threadpool_limits(limits=1):
        run()
