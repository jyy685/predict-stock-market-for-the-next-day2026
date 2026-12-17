"""Complete the previously frozen V38 Train-only comparisons."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import market_evaluation as ev
import peer_price_v38 as peer
from evaluate_v30 import Block, aligned
from review_v24 import PRIMARY, SHIFTS
from uncertainty_v44 import WINDOWS

FIELDS = ["pooled","daily","sparse12","cross","four"]


def resample(n,seed):
    rng = np.random.default_rng(seed)
    s = rng.integers(n,size=(3000,(n+4)//5))
    take = ((s[:,:,None]+np.arange(5))%n).reshape(len(s),-1)[:,:n]
    count = np.zeros((len(s),n))
    np.add.at(count,(np.arange(len(s))[:,None],take),1)
    return count


def controls(key,b,scores):
    with np.load(f"outputs/v27/{key}.npz") as q, np.load(f"outputs/v29/{key}.npz") as r:
        for old in [q,r]:
            np.testing.assert_array_equal(old["date"],b.date)
            np.testing.assert_allclose(old["V21"],b.base,atol=1e-8,rtol=0)
        prior = {"binary":q["binary20"],"ordinal":q["ordinal20"],"flat":r["hurdle"]}
    # Compare the actual changes from V21, avoiding correlation from a shared daily score.
    return [dict(period=key,day=day,model=m,reference=ref,
                 corr=np.corrcoef((scores[m]-b.base)[a:c],(v-b.base)[a:c])[0,1])
            for day,a,c in zip(b.days,b.bounds[:-1],b.bounds[1:]) for m in ("increment","price","full")
            for ref,v in prior.items()]


def review(key,keys):
    origin,start,end = peer.WINDOWS[key]
    b = Block(*aligned(key,origin,start,end,keys))
    with np.load(peer.CACHE/(key+".npz")) as z:
        np.testing.assert_array_equal(z["date"],b.date)
        assert int(z["stop"])==origin-2
        values = {m:z[m] for m in peer.CANDIDATES}
    np.testing.assert_array_equal(values["V21"],b.base)
    c = resample(len(b.n),381216+origin)
    den = ev.quadratic(c,b.pairs)
    correlations = controls(key,b,values)
    records,sim = [],{}
    sd = np.sqrt(np.bincount(b.idx,weights=(b.base-b.level[b.idx])**2)/b.n)
    for m,s in values.items():
        if m=="V21":
            continue
        _,wins,pairs,level,_ = ev.block_metrics(b.y,b.date,s)
        np.testing.assert_array_equal(b.pairs,pairs)
        if not m.endswith("_alone"):
            np.testing.assert_allclose(level,b.level,atol=1e-10,rtol=0)
            scale = np.sqrt(np.bincount(b.idx,weights=(s-level[b.idx])**2)/b.n)
            np.testing.assert_allclose(sd,scale,atol=1e-10,rtol=0)
        ref = "price" if m=="full" or m.startswith("full_fake") else ("price_alone" if m=="full_alone" else "V21")
        row = b.compare(m,ref,wins)
        row["four"] = (ev.quadratic(b.four,wins)/b.four_den).mean() if b.four is not None else np.nan
        sim[m] = ev.quadratic(c,wins-b.wins[ref])/den
        row["low"],row["high"] = np.quantile(sim[m],[.025,.975])
        records.append(dict(period=key,**row))
    return records,sim,correlations


def run():
    keys = pd.read_parquet("Train.parquet",columns=["date_enc","Stk_enc","label","sample_id"])
    keys = keys.sort_values(["date_enc","Stk_enc"]).reset_index(drop=True)
    assert keys.sample_id.is_unique and keys.label.isin([0,1]).all()
    rows,correlations,samples = [],[],[]
    for k in WINDOWS:
        result,s,c = review(k,keys)
        rows.extend(result)
        correlations.extend(c)
        if k in PRIMARY:
            samples.append(s)
        print(k,flush=True)
    data = pd.DataFrame(rows)
    tracking = pd.read_csv(peer.OUT/"tracking.csv")
    assert not tracking.duplicated(["period","date","kind"]).any()
    track = tracking.groupby(["period","kind"])[["return","gap","intraday"]].mean()
    rmse = np.sqrt(track)
    r = rmse["return"].unstack().loc[PRIMARY].mean()
    checks = {"tracking":r.real<min(r.market,r[["fake"+str(k) for k in range(4)]].mean())}
    summaries = []
    for name,group in data.groupby("model",sort=False):
        folds = group.set_index("period")
        main = folds.loc[PRIMARY]
        row = dict(model=name,reference=main.reference.iloc[0],pooled=main.pooled.mean(),daily=main.daily.mean())
        low,high = np.quantile(np.mean([s[name] for s in samples],axis=0),[.025,.975])
        row.update(low=low,high=high)
        for f in FIELDS:
            col = "gain_"+f
            row.update({f:main[f].mean(),col:main[col].mean(),
                        "wins_"+f:(main[col]>0).sum(),"shift_"+f:folds.loc[SHIFTS,col].mean(),
                        "frozen_"+f:folds.loc["frozen",col]})
        summaries.append(row)
    summary = pd.DataFrame(summaries).set_index("model")
    for name,refs in [("increment",peer.FAKE_I),("full",peer.FAKE_F)]:
        row = summary.loc[name]
        for f in FIELDS if name=="increment" else FIELDS[:3]:
            col = "gain_"+f
            checks[name+"_"+f] = row[col]>0
            if f in FIELDS[:3]:
                checks[name+"_control_"+f] = row[col]>summary.loc[refs,col].mean()
                checks[name+"_shift_"+f] = row["shift_"+f]>0
                checks[name+"_frozen_"+f] = row["frozen_"+f]>0
                if name=="increment":
                    checks["wins_"+f] = row["wins_"+f]>=2
    peer.save(summary.reset_index(),"summary.csv")
    peer.save(rmse.reset_index(),"rmse.csv")
    peer.save(data,"folds.csv")
    peer.save(pd.DataFrame(correlations),"comparison.csv")
    peer.save(pd.DataFrame([dict(check=k,passed=v) for k,v in checks.items()]),"checks.csv")
    print(summary[["reference","gain_pooled","gain_sparse12","gain_daily","gain_four","low","high"]].round(7).to_string())
    print("RMSE",r.to_dict(),"pass",all(checks.values()))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
