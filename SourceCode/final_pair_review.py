"""Only cached Train out-of-sample predictions, never public scores or competition Test."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

import pair_scores_v36 as history

ROOT = Path("Results/rules_20261215")
SEED = 261215
BLOCKS = ["100","150","200"]


def describe(scenario,score):
    """The upside is hypothetical, conditional on the better entry counting."""
    d = score-score[:,[-1]]
    data = []
    for j,model in enumerate(history.NAMES[:-1]):
        data.append(dict(scenario=scenario,model=model,n=len(score),
                         auc=score[:,j].mean(),ref=score[:,-1].mean(),
                         score_corr=np.corrcoef(score[:,j],score[:,-1])[0,1],
                         wins=np.mean(d[:,j]>0),better_005=np.mean(d[:,j]>=.005),
                         better_01=np.mean(d[:,j]>=.01),upside=np.maximum(d[:,j],0).mean()))
    return data


def two_auc(y,score,keep):
    # Compute two rank-sum AUCs on complementary subsets using one sort.
    order = np.argsort(score,kind="stable")
    if (np.diff(score[order])==0).any():
        return [roc_auc_score(y[ix],score[ix]) for ix in (keep,~keep)]
    z = y[order]
    selected = keep[order]
    res = []
    for ix in (selected,~selected):
        yy = z[ix]
        p = int(yy.sum())
        res.append(np.sum(np.cumsum(1-yy)*yy)/p/(len(yy)-p))
    return res


def paired_splits(origin,table,draws=200):
    raw = np.load(f"outputs/v21/{origin}.npz")
    y = raw["label"].astype(np.int32)
    scores = [raw["V21"],raw["V12"],np.load(f"outputs/v8_mix{origin}.npz")["mixed"][:len(y)]]
    models = ["V21","V12","V8-A"]
    cols = [history.NAMES.index(k) for k in models]
    ends = np.r_[0,np.unique(raw["date"],return_counts=True)[1].cumsum()]
    for j,p in zip(cols,scores):
        np.testing.assert_allclose(roc_auc_score(y,p),table.complete()[j],atol=1e-10,rtol=0)
    rng = np.random.default_rng(SEED+int(origin))
    days = np.array([rng.choice(50,18,replace=False) for _ in range(draws)])
    date = np.stack([table.samples(daygroup)[:,cols] for daygroup in (days[:,:5],days[:,5:])],axis=1)
    row = np.empty_like(date)
    for i,dd in enumerate(days):
        idx = np.concatenate([np.arange(ends[t],ends[t+1]) for t in dd])
        mask = np.zeros(len(idx),bool)
        mask[rng.choice(len(mask),round(.3*len(mask)),replace=False)] = True
        for j,p in enumerate(scores):
            row[i,:,j] = two_auc(y[idx],p[idx],mask)
            if i==0:
                np.testing.assert_allclose(row[i,:,j],[roc_auc_score(y[idx[k]],p[idx[k]]) for k in (mask,~mask)],
                                           rtol=0,atol=1e-10)
                np.testing.assert_allclose(date[i,:,j],[roc_auc_score(y[ii],p[ii]) for ii in
                    (idx[np.isin(raw["date"][idx],dd[:5]+int(origin))],idx[np.isin(raw["date"][idx],dd[5:]+int(origin))])],
                    rtol=0,atol=1e-10)
    return row,date


def splits(label,raw):
    data = []
    for j,m in enumerate(("V12","V8-A"),1):
        a,b = (raw[:,:,j]-raw[:,:,0]).T
        behind = a<0
        data.append(dict(scenario=label,model=m,n=len(a),gap_corr=np.corrcoef(a,b)[0,1],
                         behind=behind.sum(),reversals=np.sum(behind & (b>0)),
                         big_reversals=np.sum(behind & (b>=.005)),
                         mean_upside_when_behind=np.maximum(b[behind],0).mean()))
    return data


def main():
    tables = {k:history.panel(k) for k in BLOCKS+["frozen"]}
    assert history.NAMES[-1]=="V21" and max(t.days.max() for t in tables.values())==249
    ix = np.asarray(list(combinations(range(17),4)))+np.arange(4)*11
    assert ix.shape==(2380,4) and np.diff(ix,axis=1).min()==12
    partial = [tables[k].samples(ix) for k in BLOCKS]
    out = describe("sparse4",np.vstack(partial))
    for key,item in zip(BLOCKS,partial):
        out.extend(describe("sparse4_"+key,item))
    out.extend(describe("frozen8",tables["frozen"].samples(history.draw(100,8,12,5000,history.SEED))))
    out.extend(describe("random18",np.vstack([tables[k].samples(history.draw(50,18,1,3000,history.SEED+j))
                                               for j,k in enumerate(BLOCKS)])))
    samples = [paired_splits(k,tables[k]) for k in BLOCKS]
    split = splits("row_30_70",np.concatenate([s[0] for s in samples]))
    split.extend(splits("days_5_13",np.concatenate([s[1] for s in samples])))
    print(pd.DataFrame(out).query("model in ['V8-A','V12','V7-A']").round(6).to_string(index=False))
    print(pd.DataFrame(split).round(6).to_string(index=False))
    ROOT.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(out).to_csv(ROOT/"historical_pairs.csv",index=False,float_format="%.10g",lineterminator="\n")
    pd.DataFrame(split).to_csv(ROOT/"split_sensitivity.csv",index=False,float_format="%.10g",lineterminator="\n")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
