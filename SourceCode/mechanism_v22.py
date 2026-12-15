"""Additional Train-only analyses. Scores and group memberships are already frozen."""
import os
for variable in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[variable] = "2"

from pathlib import Path
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from features_v22 import SEED,CACHE,OUT,ROLL,OFFSET,save
from train_v22 import hashes
from groups_v22 import uncertainty
from evaluation_v22 import historical
from evaluate_v12 import sparse_four
from dispersion_v12 import bootstrap_counts
from market_evaluation import block_metrics, quadratic


def adjusted_gap(data,boot,code):
    same = data.price_turn_same.to_numpy(int)
    matrix = np.vstack([np.ones(len(data)),boot])
    weight = np.zeros(len(matrix))
    numer = np.zeros((len(matrix),2))
    y = data[["continued","signed_next"]].to_numpy()
    useful = 0
    cells = 0
    for group in np.unique(code):
        a,b = (code==group)&(same==1),(code==group)&(same==0)
        if not a.any() or not b.any():
            continue
        useful += int(a.sum()+b.sum())
        cells += 1
        ca,cb = matrix[:,a].sum(1),matrix[:,b].sum(1)
        w = ca*cb/np.maximum(ca+cb,1.)
        delta = matrix[:,a]@y[a]/np.maximum(ca[:,None],1.)-matrix[:,b]@y[b]/np.maximum(cb[:,None],1.)
        numer += w[:,None]*delta
        weight += w
    if weight[0]<=0:
        raise ValueError("No common support for this assessment")
    gaps = numer[weight>0]/weight[weight>0,None]
    records = []
    for i,outcome in enumerate(("continued","signed_next")):
        records.append(dict(outcome=outcome,gap=gaps[0,i],low=np.quantile(gaps[1:,i],.025),
                            high=np.quantile(gaps[1:,i],.975),n=useful,cells=cells,valid=len(gaps)-1))
    return records


def explain_groups(daily):
    out = []
    for panel,keys in (("rolling",ROLL),("offset",OFFSET)):
        data = pd.concat([daily[daily.period==key] for key in keys],ignore_index=True)
        boot = np.column_stack([bootstrap_counts(50,SEED+100+i) for i in range(3)])
        state = np.repeat(np.arange(3),50)*4+data.cell.to_numpy(int)
        for name,z in (("state",state),("price_strength",state*2+(abs(data.late.to_numpy())>=.5)),
                       ("activity",state*2+(data.activity_factor.to_numpy()>=1.))):
            out.extend(dict(panel=panel,controls=name,**row) for row in adjusted_gap(data,boot,z))
    return pd.DataFrame(out)


def explain_pairs(scores,folds):
    with np.load(CACHE/"Train_audit.npz") as cache:
        dates,labels = cache["dates"],cache["label"]
    masks = sparse_four()
    appearances = masks.T@masks
    days = np.arange(50)
    gap = abs(days[:,None]-days[None,:])
    kept = (gap>=12)&(appearances>0)
    groups = {"short":(gap>0)&(gap<12),"long":gap>=12,
              "multiple":(gap>0)&(gap%12==0),"other":(gap>=12)&(gap%12!=0),
              "four_seen":kept,"four_missed":(gap>=12)&(~kept)}
    assert (kept&(gap<12)).sum()==0
    rows = []
    for k in (*ROLL,*OFFSET):
        base,d,y = historical(k,dates,labels)
        idx = d-d.min()
        _,old,pairs,_,_ = block_metrics(y,d,base)
        w = quadratic(masks,pairs)
        for signal in ("late","joint","agreement"):
            a = scores.loc[scores.period==k,"change_"+signal].to_numpy()
            _,wins,_,_,_ = block_metrics(y,d,base+a[idx])
            diff = wins-old
            row = dict(period=k,signal=signal,panel="rolling" if k in ROLL else "offset")
            for tag,g in groups.items():
                row["n_"+tag] = int(np.triu(g,1).sum())
                row[tag] = diff[g].sum()/pairs[g].sum() if g.any() else np.nan
            row["weighted4"] = (appearances*diff).sum()/(appearances*pairs).sum()
            row["equal4"] = np.mean(quadratic(masks,diff)/w)
            ref = folds[(folds.period==k)&(folds.model=="V21+"+signal)].iloc[0]
            np.testing.assert_allclose([row["long"],row["equal4"]],[ref.delta_long12,ref.four],
                                       rtol=0,atol=1e-9)
            rows.append(row)
    return pd.DataFrame(rows)


def run():
    record = json.loads((CACHE/"training_manifest.json").read_text(encoding="utf-8"))
    assert hashes([Path(k) for k in record["frozen_hash"]])==record["frozen_hash"]
    daily = pd.read_csv(OUT/"train_scores.csv")
    folds = pd.read_csv(OUT/"train_folds.csv")
    assert daily.date_enc.max()<=249
    groups = uncertainty(daily)
    details = explain_groups(daily)
    pairs = explain_pairs(daily,folds)
    save(groups,"train_contrasts.csv")
    save(details,"adjusted_contrasts.csv")
    save(pairs,"spacing.csv")
    print(details.round(6).to_string(index=False))
    print(pairs.groupby(["panel","signal"]).mean(numeric_only=True).round(6).to_string())


if __name__=="__main__":
    with threadpool_limits(limits=2):
        run()
