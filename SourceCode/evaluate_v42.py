"""Verify V42 row alignment and compare raw out-of-sample scores to V21."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

import snapshots_v42 as s
import market_evaluation as ev
from pair_market_v24 import aligned

ORIGINS = {"100":(100,100,149),"150":(150,150,199),"200":(200,200,249),
           "frozen":(100,150,249),"validation":(250,250,274)}
MAIN = ["100","150","200"]
METRICS = ["pooled","daily","sparse12","four","far","market_rho","score_sd","spread_rho"]
SEEDS = [42,117]
CONTRASTS = [("B","A"),("C","B"),("D","B"),("E","A"),("E","D"),("E","H"),
             ("E","E_random"),("F","E"),("F","F_self"),("F","F_null"),("G","F"),
             ("G","G_self"),("G","G_null"),("E_deep","E"),("G_pair","G"),("G_joint","G")]


def save(data,name):
    pd.DataFrame(data).to_csv(s.OUT/(name+".csv"),index=False,float_format="%.10g",lineterminator="\n")


def read():
    cols = ["date_enc","Stk_enc","sample_id","label"]
    keys = pd.concat([pd.read_parquet(x+".parquet",columns=cols) for x in ["Train","Validation"]])
    keys = keys.sort_values(["date_enc","Stk_enc"]).reset_index(drop=True)
    y = s.files()["target"]
    valid = y>=0
    np.testing.assert_array_equal(valid.sum(axis=1),keys.groupby("date_enc").size())
    np.testing.assert_array_equal(keys.label,y[valid])
    assert not keys.sample_id.duplicated().any() and not keys.duplicated(["date_enc","Stk_enc"]).any()
    assert np.all(valid[:,:-1]>=valid[:,1:])
    return keys,valid


def predictions(name,origin,first,last,valid,storage=s.STORE):
    a,b = first-origin,last+1-origin
    group = []
    for seed in SEEDS:
        with np.load(storage/f"{name}_{origin}_{seed}.npz") as f:
            assert int(f["fit_max"])==origin-2
            arr = f["scores"][a:b]
            assert arr.shape==(b-a,s.N) and np.isfinite(arr).all()
            group.append(arr[valid[first:last+1]].astype(float))
    return np.stack(group)


def checkpoint_summary(models):
    logs,gate = [],[]
    for name in models:
        for origin in [100,150,200,250]:
            for seed in SEEDS:
                with np.load(s.STORE/f"{name}_{origin}_{seed}.npz") as f:
                    logs.append(dict(model=name,seed=seed,origin=origin,end=int(f["fit_max"]),
                                     **{f"epoch{k+1}":v for k,v in enumerate(f["loss"])}))
                    for j,weights in enumerate(f["gates"]):
                        np.testing.assert_allclose(weights.sum(),1,atol=1e-5)
                        gate.append(dict(model=name,origin=origin,seed=seed,date_enc=j+origin,
                                         **dict(zip(["own",*s.LAYERS],weights))))
    save(logs,"training")
    save(gate,"gates")


def evaluate(models,tag="",storage=s.STORE):
    keys,valid = read()
    records,per_seed,day_records,paired = [],[],[],[]
    shifts = {}
    four = np.array(list(combinations(range(17),4)))+11*np.arange(4)
    mask = np.zeros((len(four),50))
    mask[np.arange(len(four))[:,None],four] = 1.
    contrasts = [(m,"V21") for m in models]+[(m,b) for m,b in CONTRASTS if m in models and b in models]
    for period,(origin,first,last) in ORIGINS.items():
        dates,y,ref = aligned(period,origin,first,last,keys)
        days,count = np.unique(dates,return_counts=True)
        idx = dates.astype(int)-first
        rate = np.bincount(idx,weights=y)/count
        far = np.abs(days[None,:]-days[:,None])>=12
        matrices,daily = {},{}
        for name in ["V21",*models]:
            if name=="V21":
                p = ref
            else:
                values = predictions(name,origin,first,last,valid,storage)
                p = values.mean(axis=0)
                for seed,one in zip(SEEDS,values):
                    per_seed.append(dict(model=name,period=period,seed=seed,pooled=roc_auc_score(y,one)))
            stats,wins,pairs,level,dauc = ev.block_metrics(y,dates,p)
            matrices[name],daily[name] = wins,dauc
            spread = np.sqrt(np.bincount(idx,weights=(p-level[idx])**2)/count)
            rows = dict(model=name,period=period,pooled=stats["pooled"],daily=stats["daily"],
                        sparse12=stats["sparse12"],market_rho=spearmanr(level,rate).statistic,
                        score_sd=spread.mean(),spread_rho=spearmanr(spread,rate*(1-rate)).statistic,
                        far=wins[far].sum()/pairs[far].sum())
            if period in MAIN:
                rows["four"] = (ev.quadratic(mask,wins)/ev.quadratic(mask,pairs)).mean()
            records.append(rows)
            for d,u,z,a,r in zip(days,level,spread,dauc,rate):
                day_records.append(dict(model=name,period=period,date_enc=d,mean_score=u,
                                        sd=z,auc=a,next_rate=r))
        for m,b in contrasts:
            delta = matrices[m]-matrices[b]
            weights = ev.draws(len(days))
            w = weights[np.random.default_rng(4271+first).permutation(len(weights))]
            dist = ev.quadratic(w,delta)/ev.quadratic(w,pairs)
            perday = w@(daily[m]-daily[b])/len(days)
            if period in MAIN:
                shifts.setdefault((m,b),[]).append(np.stack([dist,perday]))
            lo,hi = np.quantile(dist,[.025,.975])
            paired.append(dict(period=period,model=m,base=b,pooled=delta.sum()/pairs.sum(),
                               daily=np.mean(daily[m]-daily[b]),daily_wins=np.sum(daily[m]>daily[b]),
                               low=lo,high=hi))
        print(tag,period,"complete",flush=True)
    stats = pd.DataFrame(records)
    vals = stats[stats.period=="validation"].set_index("model")
    frozen = stats[stats.period=="frozen"].set_index("model")
    block = stats[stats.period.isin(MAIN)]
    summary = block.groupby("model",sort=False)[METRICS].mean()
    for k in ("pooled","daily","sparse12"):
        summary["frozen_"+k] = frozen[k]
        summary["val_"+k] = vals[k]
    summary["delta_v21"] = summary.pooled-summary.loc["V21","pooled"]
    pairs_out = []
    for (m,b),dist in shifts.items():
        avg = np.mean(dist,axis=0)
        lo,hi = np.quantile(avg,[.025,.975],axis=1)
        change = summary.loc[m]-summary.loc[b]
        diff = block.loc[block.model==m,"pooled"].to_numpy()-block.loc[block.model==b,"pooled"].to_numpy()
        pairs_out.append(dict(model=m,base=b,wins=int((diff>0).sum()),lo_pooled=lo[0],hi_pooled=hi[0],
                              lo_daily=lo[1],hi_daily=hi[1],**change.to_dict()))
    save(stats,tag+"folds")
    save(per_seed,tag+"seeds")
    save(paired,tag+"paired_by_period")
    save(pairs_out,tag+"contrasts")
    save(day_records,tag+"daily")
    save(summary.reset_index(),tag+"summary")
    print(summary[["pooled","daily","sparse12","four","frozen_pooled","val_pooled","val_daily"]].to_string())


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full",action="store_true")
    parser.add_argument("--extra",action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.extra:
            from net_v42 import EXTRA
            CONTRASTS.extend([("G",x) for x in EXTRA])
            evaluate(["G",*EXTRA],"extra_")
        elif args.full:
            evaluate(["B","C","D","E","F","G","G_joint"],"full_",s.STORE/"full")
        else:
            from net_v42 import VARIANTS
            checkpoint_summary(list(VARIANTS))
            evaluate(list(VARIANTS))
