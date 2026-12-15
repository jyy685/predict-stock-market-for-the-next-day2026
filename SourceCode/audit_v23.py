"""Reconstruct the unchanged V23 forecast at full precision and attribute date-pair changes."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import transmission_v23 as tx


def pair_summary(y, dates, score, change, period):
    unique, idx, count = np.unique(dates, return_inverse=True, return_counts=True)
    np.testing.assert_array_equal(idx, np.repeat(np.arange(len(count)), count))
    if change.shape != count.shape or not np.isfinite(change).all():
        raise ValueError("Invalid day correction")
    base = np.bincount(idx, weights=score) / count
    last = base + change
    positive = np.bincount(idx, weights=y)
    negative = count - positive
    rate = positive / count
    denom = np.outer(positive, negative)
    boundaries = np.r_[0, count.cumsum()]
    before = tx.ev.compare_matrix(y, score, boundaries)
    after = tx.ev.compare_matrix(y, score + change[idx], boundaries)
    jump = after - before
    np.testing.assert_array_equal(jump.diagonal(), np.zeros(len(count)))
    i, j = np.triu_indices(len(count), 1)
    older, newer = base[i]-base[j], last[i]-last[j]
    switched = np.sign(older) != np.sign(newer)
    gap = rate[i]-rate[j]
    # If every stock on a day got exactly its daily score, changing the order of
    # two days changes the number of correct pairs by n_i*n_j*(p_i-p_j).
    day_gain = .5 * (np.sign(newer) - np.sign(older)) * count[i] * count[j] * gap
    exact_gain = jump[i,j] + jump[j,i]
    weight = denom.sum()
    change_in_order = np.select(
        [switched & (day_gain>0.), switched & (day_gain<0.), switched],
        ["corrected", "worsened", "tie"], default="kept")
    pairs = pd.DataFrame(dict(period=period, day_i=unique[i], day_j=unique[j],
                              rank=change_in_order, rate_gap=abs(gap), prior_gap=abs(older),
                              after_gap=abs(newer), total=exact_gain/weight, day_only=day_gain/weight))
    pairs["within_overlap"] = pairs.total - pairs.day_only
    np.testing.assert_allclose(pairs.total.sum(), jump.sum()/weight, rtol=0, atol=1e-12)
    # Check the day-only expression independently with a full tied-score AUC matrix.
    def day_wins(level):
        return denom * (.5 + .5*np.sign(level[:,None] - level[None,:]))
    np.testing.assert_allclose(pairs.day_only.sum(), (day_wins(last)-day_wins(base)).sum()/weight,
                               rtol=0,atol=1e-12)
    groups = []
    masks = {k: pairs["rank"].eq(k) for k in ("kept","corrected","worsened","tie")}
    masks.update(all=np.ones(len(pairs),bool), switched=switched,
                 rate_gap_large=abs(gap)>=.3, rate_gap_small=abs(gap)<.3)
    wider = np.abs(newer) > np.abs(older)
    correct = gap*older > 0
    for name, flag in [("correct",correct), ("wrong",~correct)]:
        masks["kept_"+name+"_wider"] = ~switched & flag & wider
        masks["kept_"+name+"_narrower"] = ~switched & flag & ~wider
    for name, mask in masks.items():
        match = pairs.loc[mask]
        groups.append(dict(period=period, category=name, pairs=len(match), moved=int((match.total!=0).sum()),
                           total=match.total.sum(), day_only=match.day_only.sum(),
                           within_overlap=match.within_overlap.sum()))
    drop = 1. - np.eye(len(count))
    loo = tx.ev.quadratic(drop,jump)/tx.ev.quadratic(drop,denom)
    dates_out = pd.DataFrame(dict(period=period, date_enc=unique, removed_gain=loo,
                                  deleted_effect=jump.sum()/weight-loo))
    return groups, dates_out


def sparse_attribution(table, truth):
    """Use the same V23 calendars. Check whether a daily-mean-only comparison gets the sign right."""
    pred, dates, y, score, _ = tx.forecast(table, truth, *tx.EARLY)
    ids = dates - 50
    count = np.bincount(ids)
    p = np.bincount(ids,weights=y)
    den = np.outer(p,count-p)
    means = np.bincount(ids,weights=score)/count
    shift = pred.joint.to_numpy()
    bounds = np.r_[0,count.cumsum()]
    initial = tx.ev.compare_matrix(y,score,bounds)
    final = tx.ev.compare_matrix(y,score+shift[ids],bounds)
    old = np.sign(means[:,None]-means[None,:])
    new = means + shift
    updated = np.sign(new[:,None]-new[None,:])
    moved = old != updated
    np.testing.assert_array_equal(np.diag(initial),np.diag(final))
    frame = pd.read_csv(tx.OUT/"wide.csv")
    rows = []
    for n,horizon in [(16,200),(18,225)]:
        schedule = tx.sample_dates(tx.ft.SEED+n,horizon,n)
        weight = tx.subset_sum(den,schedule)
        actual = tx.subset_sum(final-initial,schedule)/weight
        same = tx.subset_sum((final-initial)*~moved,schedule)/weight
        scalar = tx.subset_sum(.5*(updated-old)*den,schedule)/weight
        unchanged = tx.subset_sum(moved,schedule)==0
        nonzero = (np.abs(scalar)>1e-12)&(np.abs(actual)>1e-12)
        expected = frame[(frame.model=="joint")&(frame.reference==tx.BASE)&(frame.days==n)]
        np.testing.assert_allclose(actual.mean(),expected.delta.iloc[0],atol=6e-11,rtol=0.)
        rows.append(dict(days=n, draws=len(actual), delta=actual.mean(), day_only=scalar.mean(),
                         kept=same.mean(), switched=(actual-same).mean(),
                         no_switch=int(unchanged.sum()),
                         no_switch_actual_change=int(np.sum(unchanged & (np.abs(actual)>1e-12))),
                         both_nonzero=int(nonzero.sum()),
                         opposite=int(np.sum(nonzero & (actual*scalar < 0))),
                         opposite_ratio=np.mean((actual*scalar)[nonzero] < 0)))
    return pd.DataFrame(rows)


def run():
    rows, daily = [], []
    for tag, periods in [("main",tx.PRIMARY), ("diagnostic",tx.DIAGNOSTICS)]:
        table, truth = tx.panel(tag=="diagnostic")
        days = pd.read_csv(tx.OUT/f"{tag}_attribution.csv",dtype={"period":str})
        recorded = pd.read_csv(tx.OUT/f"{tag}_paired.csv",dtype={"period":str})
        for period, (_, first, last) in periods.items():
            block = days[days.period==period]
            np.testing.assert_array_equal(block.date_enc,np.arange(first,last+1))
            # Reconstruct the full-precision increment from the archived model inputs,
            # avoiding any rounded CSV ambiguity for nearly tied pairs.
            pred, dates, y, score, _ = tx.forecast(table, truth, period, periods[period])
            delta = pred.joint.to_numpy()
            np.testing.assert_allclose(delta, block["update"], atol=6e-11, rtol=0.)
            results, omit = pair_summary(y, dates, score, delta, period)
            ref = recorded[(recorded.period==period)&(recorded.model=="joint")&
                           (recorded.reference==tx.BASE)].iloc[0]
            full = next(row for row in results if row["category"]=="all")
            np.testing.assert_allclose([full["total"],omit.removed_gain.min(),omit.removed_gain.max()],
                                       [ref.delta,ref.loo_min,ref.loo_max], rtol=0.,atol=6e-11)
            rows.extend(results)
            daily.append(omit)
    pairs = pd.DataFrame(rows)
    for tag, blocks in [("rolling",tx.ROLLING),("offset",list(tx.OFFSETS))]:
        group = pairs[pairs.period.isin(blocks)].groupby("category",sort=False)
        aggregate = group[["total","day_only","within_overlap"]].mean().join(group[["pairs","moved"]].sum())
        pairs = pd.concat([pairs,aggregate.reset_index().assign(period=tag)],ignore_index=True)
    tx.write(pairs, "pair_groups")
    tx.write(pd.concat(daily,ignore_index=True), "remove_day")
    tx.write(sparse_attribution(table,truth), "pair_sampling")
    print(pairs[pairs.period=="rolling"].to_string(index=False))


if __name__ == "__main__":
    tx.pa.set_cpu_count(2)
    tx.pa.set_io_thread_count(2)
    with threadpool_limits(limits=2):
        run()
