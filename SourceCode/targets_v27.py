"""Train-only target alignment for V27. Never use a validation row as a target source."""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from threadpoolctl import threadpool_limits

OUT = Path("Results/V27")
CACHE = Path("outputs/v27")
RECORD = Path("experiments/ordinal_v27.json")
COLUMNS = ["sample_id","date_enc","Stk_enc","up_lag0","feature013","label"]
STARTS = (50, 75, 100, 125, 150, 175, 200, 225, 250)
THRESHOLDS = (.25, .50, .75)
SEED = 271215


def save(table, name):
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT/name, index=False, float_format="%.10f", lineterminator="\n")


def prefix(stop):
    if stop < 1 or stop > 249:
        raise ValueError("Train date bounds required")
    previous = pd.read_parquet("Train.parquet",columns=COLUMNS,filters=[("date_enc","<",stop)])
    # The last row per series contributes only observed fields. Never request its response.
    terminal = pd.read_parquet("Train.parquet",columns=COLUMNS[:-1],filters=[("date_enc","==",stop)])
    frame = pd.concat([previous,terminal],ignore_index=True)
    return frame.sort_values(["date_enc","Stk_enc"]).reset_index(drop=True)


def calculate(frame, stop):
    """Align targets by exact day and stock. The last day has no future source in the prefix."""
    if (stop < 1 or stop > 249 or frame.date_enc.min()!=0 or frame.date_enc.max()!=stop
            or frame.date_enc.nunique()!=stop+1 or not frame.date_enc.is_monotonic_increasing
            or not frame.loc[frame.date_enc<stop,"label"].isin([0,1]).all() or not frame.sample_id.is_unique
            or frame.duplicated(["date_enc","Stk_enc"]).any()):
        raise ValueError("Expected a continuous unique Train prefix with no later dates")
    # Do not align by row shift. A returned stock after a suspension may have no predecessor.
    current = frame.loc[frame.date_enc < stop, ["date_enc","Stk_enc","sample_id","label"]].reset_index(drop=True)
    days = current.date_enc.to_numpy()
    key = pd.MultiIndex.from_frame(frame[["date_enc","Stk_enc"]])
    future = pd.MultiIndex.from_arrays([days+1,current.Stk_enc.to_numpy()])
    pos = key.get_indexer(future)
    exists = pos >= 0
    next_day = frame.date_enc.to_numpy()[pos[exists]]
    np.testing.assert_array_equal(next_day,days[exists]+1)
    np.testing.assert_array_equal(frame.Stk_enc.to_numpy()[pos[exists]],current.Stk_enc.to_numpy()[exists])
    flag = np.full(len(current),-1.,dtype=float)
    change = np.full(len(current),np.nan,dtype=float)
    flag[exists] = frame.up_lag0.to_numpy()[pos[exists]]
    change[exists] = frame.feature013.to_numpy()[pos[exists]]
    known = exists & np.isin(flag,[0,1])
    agreed = known & (flag==current.label.to_numpy())
    valid = known & np.isfinite(change) & (change!=0.)
    eligible = valid & agreed
    daily = pd.DataFrame(index=pd.Index(np.arange(stop),name="date_enc"))
    for name, mask in [("rows",np.ones(len(current),bool)), ("paired",exists),
                       ("known",known), ("agreed",agreed), ("valid",valid), ("eligible",eligible)]:
        daily[name]=np.bincount(days[mask],minlength=stop)
    daily["source_day"]=daily.index+1
    daily["agreement"]=daily.agreed/daily.known.clip(lower=1)
    daily["coverage"]=daily.valid/daily.rows
    daily["usable"]=daily.eligible/daily.rows
    rising = np.full(stop,np.inf)
    falling = np.full(stop,-np.inf)
    pos_valid = valid & (flag==1)
    neg_valid = valid & (flag==0)
    np.minimum.at(rising,days[pos_valid],change[pos_valid])
    np.maximum.at(falling,days[neg_valid],change[neg_valid])
    daily["separated"] = np.isfinite(rising)&np.isfinite(falling)&(rising>=falling)
    daily["rank_gap"] = np.where(daily.separated,rising-falling,np.nan)
    totals = {name:int(daily[name].sum()) for name in ("rows","paired","known","agreed","valid","eligible")}
    overall = totals["agreed"]/max(totals["known"],1)
    coverage = totals["valid"]/max(totals["rows"],1)
    passed = bool(overall>=.999 and daily.agreement.min()>=.99 and coverage>=.99 and
                  daily.coverage.min()>=.95 and daily.separated.mean()>=.99)
    record=dict(feature_end=stop-1,source_end=stop, input_days=stop,
                **totals,agreement=overall,min_agreement=float(daily.agreement.min()),
                coverage=coverage,min_coverage=float(daily.coverage.min()),
                separated_days=int(daily.separated.sum()),passed=passed)
    # See target_note.md. A direction-conditioned proxy and an unadjusted proxy are
    # reported even if a handful of outliers spoil perfect day-level separation.
    can_rank = bool(overall>=.999 and daily.agreement.min()>=.99 and coverage>=.99
                    and daily.coverage.min()>=.95)
    record["proxy_eligible"] = can_rank
    if can_rank:
        result = current.loc[eligible,["date_enc","sample_id","label"]].copy()
        value = pd.Series(change[eligible],index=result.index)
        group = value.groupby(result.date_enc)
        n = group.transform("size")
        negatives = n-result.label.groupby(result.date_enc).transform("sum")
        ranks = (group.rank(method="average")-.5)/n
        within = value.groupby([result.date_enc,result.label]).rank(method="average")
        proxy = (within-.5+result.label*negatives)/n
        if not (ranks.between(0,1,inclusive="neither").all() and
                proxy.between(0,1,inclusive="neither").all()):
            raise ValueError("Invalid forward relative returns")
        result["raw_rank"] = ranks.to_numpy(float)
        result["ordinal"] = proxy.to_numpy(float)
        misclassified = (ranks > negatives/n) != (result.label==1)
        np.testing.assert_array_equal(proxy>negatives/n,result.label==1)
        daily["boundary_disagree"] = np.bincount(result.date_enc[misclassified],minlength=stop)
        record["boundary_disagree"] = int(misclassified.sum())
        for value in THRESHOLDS:
            change_class = (ranks>value)!=(proxy>value)
            name = f"threshold_disagree_{int(value*100)}"
            daily[name] = np.bincount(result.date_enc[change_class],minlength=stop)
            record[name] = int(change_class.sum())
    else:
        # No proxy is attempted if the individual stock/date alignment is unreliable.
        result = current[["date_enc","sample_id","label"]].copy()
    return result.reset_index(drop=True), daily.reset_index(), record


def for_origin(origin):
    if origin not in STARTS:
        raise ValueError("Unknown historical fitting origin")
    stop = origin-2
    return calculate(prefix(stop),stop)


def run():
    audits, daily = [], []
    for origin in STARTS:
        targets, stats, data = for_origin(origin)
        audits.append(dict(origin=origin,**data))
        daily.append(stats.assign(origin=origin))
        print(origin,data,flush=True)
        del targets
    save(pd.DataFrame(audits),"alignment.csv")
    save(pd.concat(daily,ignore_index=True),"alignment_days.csv")


if __name__ == "__main__":
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with threadpool_limits(limits=2):
        run()
