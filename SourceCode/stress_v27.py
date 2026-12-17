"""Prespecified stock weighting, order placebo and direction-risk diagnostics for V27."""
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from threadpoolctl import threadpool_limits

import evaluate_v27 as ev27
import inference_v27 as api
import market_evaluation as ev
import ordinal_v27 as ordinal
import targets_v27 as tx


SEEDS = [tx.SEED+i for i in range(1,5)]
BASE, MAIN = ev27.BASE, ev27.MAIN
EXTRA = [BASE, "ordinal10", MAIN, "ordinal30", "binary20", "shuffle20"]


def value(y, dates, score):
    m, _, _, _, _ = ev.block_metrics(y,dates,score)
    return {k:m[k] for k in ("pooled","daily","cross","sparse12")}


def weighted(data):
    rows, directions = [], []
    for period in [*ev27.ROLLING,"frozen",*ev27.OFFSETS,"validation"]:
        pred, dates, y, _, _ = ev27.archive(period,data,EXTRA)
        days, ids = np.unique(dates,return_inverse=True)
        n = np.bincount(ids)
        rate = np.bincount(ids,weights=y)/n
        scores = {}
        for name, array in pred.items():
            m,wins,den,level,daily = ev.block_metrics(y,dates,array)
            row = {k:m[k] for k in ("pooled","daily","cross","sparse12")}
            if len(days)==50:
                masks = ev27.review.sparse_four()
                row["four"] = (ev.quadratic(masks,wins)/ev.quadratic(masks,den)).mean()
            if name==BASE:
                common = level
                old = row
            else:
                np.testing.assert_allclose(level,common,atol=1e-10,rtol=0.)
            scores[name]=daily
            rows.append(dict(period=period,model=name,**row,**{"delta_"+k:v-old[k] for k,v in row.items()}))
        for i, day in enumerate(days):
            directions.append(dict(period=period,date_enc=day,rate=rate[i],base_mean=common[i],
                                   hit=(common[i]>0)==(rate[i]>.5),
                                   **{name:s[i]-scores[BASE][i] for name,s in scores.items() if name!=BASE}))
    full = pd.DataFrame(rows)
    direction = pd.DataFrame(directions)
    for label, group in [("rolling",ev27.ROLLING),("offset",ev27.OFFSETS)]:
        avg = full[full.period.isin(group)].groupby("model",sort=False).mean(numeric_only=True)
        full = pd.concat([full,avg.reset_index().assign(period=label)],ignore_index=True)
        direction = pd.concat([direction,direction[direction.period.isin(group)].assign(period=label)],
                              ignore_index=True)
    cols = [k for k in EXTRA if k!=BASE]
    stats = direction.groupby(["period","hit"],sort=False)
    summary = stats[cols].mean().assign(days=stats.size())
    tx.save(full,"blend.csv")
    tx.save(summary.reset_index(),"direction.csv")
    tx.save(ev27.wide(data,EXTRA),"wide_stress.csv")
    return full


def extra_placebos(history,source,stop,obs_by_period,data):
    aligned, _, record = tx.calculate(source,stop)
    if not record["proxy_eligible"]:
        raise ValueError("Invalid training alignment")
    ix = pd.Index(history.sample_id).get_indexer(aligned.sample_id)
    if (ix<0).any() or np.any(np.diff(ix)<=0):
        raise ValueError("Order placebo lost alignment")
    x = history.iloc[ix][ordinal.INPUTS]
    y = aligned.label.to_numpy(np.int8)
    dates = aligned.date_enc.to_numpy()
    rank = aligned.ordinal.to_numpy()
    streams, summaries = {}, []
    for period, obs in obs_by_period.items():
        pred, d, labels, _, _ = ev27.archive(period,data,[BASE,MAIN,"shuffle20"])
        np.testing.assert_array_equal(obs.date_enc,d)
        ids = np.unique(d,return_inverse=True)[1]
        streams[period] = (pred[BASE],d,labels,ids,obs[ordinal.INPUTS])
        for name,vector in pred.items():
            summaries.append(dict(period=period,model=name,**value(labels,d,vector)))
    for i,seed in enumerate(SEEDS):
        ranks = ordinal.shuffled(rank,y,dates,seed)
        model = ordinal.experts(x,dates,ranks)
        for period,(base,d,labels,ids,visible) in streams.items():
            heads = ordinal.contexts(model,visible,ids)
            vector = ordinal.combine(base,d,{"shuffle":heads})["shuffle20"]
            summaries.append(dict(period=period,model=f"permutation_{seed}",**value(labels,d,vector)))
        print("V27 stress",stop,seed,flush=True)
    return summaries


def check_application(history,source,obs_by_period):
    out = []
    for method in api.CHOICES:
        fitted = api.fit(history,source,method)
        for name, obs in obs_by_period.items():
            with np.load(tx.CACHE/f"{name}.npz") as cached:
                actual = api.apply(fitted,obs,cached[BASE])
                delta = np.abs(actual-cached[method])
                np.testing.assert_allclose(actual,cached[method],rtol=0.,atol=1e-12)
                first = obs.date_enc.iloc[0]
                single = obs.loc[obs.date_enc==first]
                one = api.apply(fitted,single,cached[BASE][:len(single)])
                np.testing.assert_allclose(one,actual[:len(single)],rtol=0.,atol=1e-12)
                out.append(dict(period=name,model=method,rows=len(actual),max_abs=delta.max(),
                                single_snapshot_error=np.max(np.abs(one-actual[:len(single)]))))
    tx.save(pd.DataFrame(out),"api_check.csv")


def permutations(data):
    train = ordinal.nodes("Train")
    records = []
    for origin, schedule in ordinal.PRIMARY.items():
        stop = origin-2
        source = tx.prefix(stop)
        history = train.loc[train.date_enc<stop]
        blocks = {key:train.loc[train.date_enc.between(a,b)] for key,a,b in schedule}
        if origin==100:
            check_application(history,source,blocks)
        records.extend(extra_placebos(history,source,stop,blocks,data))
        del source,history,blocks
        gc.collect()
    detail = pd.DataFrame(records)
    rolling = detail[detail.period.isin(ev27.ROLLING)].groupby("model",sort=False).mean(numeric_only=True)
    detail = pd.concat([detail,rolling.reset_index().assign(period="rolling")],ignore_index=True)
    comparison = []
    for period, rows in detail.groupby("period",sort=False):
        measures = rows.set_index("model")
        for k in ("pooled","daily","sparse12","cross"):
            observed = measures.loc[MAIN,k]
            counter = measures.drop(index=[BASE,MAIN])[k]
            comparison.append(dict(period=period,metric=k,real=observed,baseline=measures.loc[BASE,k],
                                   matched=counter.mean(),net=observed-counter.mean(),
                                   better_than=int((observed>counter).sum()),controls=len(counter),
                                   low=counter.min(),high=counter.max()))
    summary = pd.DataFrame(comparison)
    tx.save(detail,"permutations.csv")
    tx.save(summary,"permutation_summary.csv")
    print(summary[summary.period=="rolling"].to_string(index=False),flush=True)


def run():
    data = ev27.history(True)
    full = weighted(data)
    print(full[(full.period=="rolling")&full.model.str.startswith("ordinal")].to_string(index=False),flush=True)
    permutations(data)
    record = json.loads(tx.RECORD.read_text(encoding="utf-8"))
    record["stress"] = dict(shuffle_seeds=[tx.SEED,*SEEDS],weights=[.10,.20,.30])
    for path in [Path(__file__),Path(api.__file__),tx.OUT/"stress_note.md"]:
        record["sha256"][path.name]=ev27.hashlib.sha256(path.read_bytes()).hexdigest()
    ev27.dm.save_json(tx.RECORD,record)


if __name__ == "__main__":
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with threadpool_limits(limits=3):
        run()
