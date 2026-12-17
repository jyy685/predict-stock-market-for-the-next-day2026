"""Paired follow-up for V52. Does a changed market prior transfer across models?"""
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import formula_v50 as f
import market_evaluation as ev
from transfer_v52 import CACHE, OUT, NAMES


def paired():
    details,summary = [],[]
    for branch in ("cells","net"):
        runs = []
        for period in f.WINDOWS:
            with np.load(CACHE/branch/f"{period}.npz") as z:
                base,den = z["original"],z["pairs"]
                models = {k:z[k] for k in NAMES if k!="original"}
                phase = np.eye(12)[np.arange(len(den))%12].T
                if period in f.PRIMARY:
                    runs.append(ev.paired_tests({"base":base,**models},den,f.TRAIN[period][0])[1])
                for k,mat in models.items():
                    diff = mat-base
                    details.append(dict(branch=branch,period=period,model=k,
                        pooled=diff.sum()/den.sum(),
                        daily=(diff.diagonal()/den.diagonal()).mean(),
                        sparse12=(ev.quadratic(phase,diff)/ev.quadratic(phase,den)).mean()))
        for name in models:
            frame = pd.DataFrame([r for r in details if r["branch"]==branch and r["model"]==name]).set_index("period")
            main = frame.loc[f.PRIMARY]
            lo,hi = np.quantile(np.mean([r[name] for r in runs],axis=0),[.025,.975])
            summary.append(dict(branch=branch,model=name,**main[["pooled","daily","sparse12"]].mean().to_dict(),
                    wins=(main.pooled>0).sum(),shift=frame.loc[f.SHIFTS].pooled.mean(),
                    frozen=frame.at["frozen","pooled"],low=lo,high=hi))
    f.save(details,OUT/"paired_folds.csv")
    f.save(summary,OUT/"paired.csv")
    print(pd.DataFrame(summary).round(6).to_string(index=False))


def seeds(keys):
    rows = []
    log = pd.read_csv(OUT/"net"/"training.csv")
    for period in f.PRIMARY:
        origin,a,b = f.TRAIN[period]
        table = keys[keys.date_enc.between(a,b)]
        with np.load(CACHE/"net"/f"pred_{origin}_{a}.npz") as pred:
            for k in ["original","dispersion","five","regime"]:
                raw = np.load(CACHE/"net"/f"seeds_{k}_{origin}_{a}.npy")
                ids = log.loc[(log.origin==origin)&(log["mode"]==k),"seed"]
                np.testing.assert_allclose(expit(raw.mean(axis=0)),pred[k],atol=2e-7)
                for seed,score in zip(ids,raw,strict=True):
                    rows.append(dict(period=period,model=k,seed=seed,auc=roc_auc_score(table.label,expit(score))))
    data = pd.DataFrame(rows).pivot(index=["period","seed"],columns="model",values="auc")
    for k in ["dispersion","five","regime"]:
        data["gain_"+k] = data[k]-data.original
    f.save(data.reset_index(),OUT/"seeds.csv")
    print(data.round(6).to_string())


def decompose(keys):
    """Additive AUC contributions, denominator fixed within each phase."""
    rows = []
    for period in f.PRIMARY:
        block = f.Block(*f.aligned(period,*f.TRAIN[period],keys))
        ix = np.arange(len(block.days))
        phase = np.eye(12)[ix%12].T
        den = ev.quadratic(phase,block.pairs)
        lag = np.abs(np.subtract.outer(ix,ix))
        for branch in ("cells","net"):
            with np.load(CACHE/branch/f"{period}.npz") as z:
                np.testing.assert_array_equal(z["pairs"],block.pairs)
                for k in NAMES:
                    diff = z[k]-block.wins["V21"]
                    parts = {f"lag{d}":np.mean(ev.quadratic(phase,diff*(lag==d))/den)
                             for d in range(0,len(ix),12)}
                    total = (ev.quadratic(phase,diff)/den).mean()
                    np.testing.assert_allclose(sum(parts.values()),total,atol=1e-12)
                    rows.append(dict(period=period,branch=branch,model=k,total=total,**parts))
    f.save(rows,OUT/"sparse_parts.csv")


def followup(x,y,n):
    # Chosen after observing the six historical shortlists. Diagnostic only.
    term = "-(base_liq_sd*T)"
    rows = []
    for period in f.WINDOWS:
        origin,a,b = f.TRAIN[period]
        labels,s = f.library(f.atoms(x.iloc[:origin-1],x.loc[a:b]))
        scores = s[[0,1+len(labels)+labels.index(term)]]
        count = n[a:b+1]
        old,new = f.auc_from_ranks(f.weighted_ranks(scores,count),y[a:b+1],count)[0]
        rows.append(dict(period=period,base=old,corrected=new,gain=new-old))
    f.save(rows,f.OUT/"recurring_posthoc.csv")
    risk = pd.read_csv("Results/V51/risk.csv")
    detail = risk.groupby(["period","high_risk"]).old.agg(["mean","size"]).unstack()
    detail.columns = ["normal","flagged","n_normal","n_flagged"]
    detail["gap"] = detail.flagged-detail.normal
    f.save(detail.reset_index(),OUT.parent/"V51"/"risk_by_fold.csv")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        keys,x,y,n = f.inputs()
        paired()
        seeds(keys)
        decompose(keys)
        followup(x,y,n)
