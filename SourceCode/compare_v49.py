"""Compare all three prespecified routes with exactly matched windows."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scipy.special import expit
import market_evaluation as ev
from review_v24 import PRIMARY, SHIFTS, TRAIN
from uncertainty_v44 import WINDOWS

OUT = Path("Results/V49")
COMPARISONS = [
    (47,"expanded","original"),(47,"expanded","shuffled"),(47,"within","original"),
    (48,"linear","linear_stock"),(48,"quadratic","quadratic_stock"),
    (49,"set","off"),(49,"set_prior","off_prior"),(49,"set_prior","set"),
    (49,"off_prior","off")]


def paired(ver,name,ref):
    summaries,detail,sims,daily_sims = [],[],[],[]
    for period in WINDOWS:
        with np.load(f"outputs/v{ver}/{period}.npz") as f:
            delta = f[name]-f[ref]
            den = f["pairs"]
        n = len(den)
        phase = np.eye(12)[np.arange(n)%12].T
        daily = delta.diagonal()/den.diagonal()
        detail.append(dict(version=ver,model=name,reference=ref,period=period,
                           pooled=delta.sum()/den.sum(),daily=daily.mean(),
                           days_won=int((daily>0).sum()),days=n,
                           sparse12=np.mean(ev.quadratic(phase,delta)/ev.quadratic(phase,den))))
        if period in PRIMARY:
            weights = ev.draws(n)
            order = np.random.default_rng(20261216+int(period)).permutation(len(weights))
            sims.append((ev.quadratic(weights,delta)/ev.quadratic(weights,den))[order])
            daily_sims.append((weights@daily/n)[order])
    df = pd.DataFrame(detail).set_index("period")
    main = df.loc[PRIMARY]
    row = dict(version=ver,model=name,reference=ref,days_won=main.days_won.sum(),
               positive_daily_folds=(main.daily>0).sum())
    for key in ("pooled","daily","sparse12"):
        row[key] = main[key].mean()
        row["shift_"+key] = df.loc[SHIFTS,key].mean()
        row["frozen_"+key] = df.loc["frozen",key]
    for key,samples in [("pooled",sims),("daily",daily_sims)]:
        row[key+"_lo"],row[key+"_hi"] = np.quantile(np.mean(samples,axis=0),[.025,.975])
    return row,detail


def run():
    overview = []
    for ver in [47,48,49]:
        folder = Path(f"Results/V{ver}")
        summary = pd.read_csv(folder/"summary.csv")
        folds = pd.read_csv(folder/"compared.csv")
        for k,part in folds.groupby("model",sort=False):
            m = part[part.period.isin(PRIMARY)]
            ref = summary[summary.model==k].iloc[0]
            np.testing.assert_allclose(m.pooled.mean(),ref.pooled,atol=1e-10,rtol=0)
            overview.append(dict(version=ver,model=k,pooled=ref.pooled,daily=ref.daily,
                                 sparse12=ref.sparse12,vs21=ref.gain_pooled,vs45=m.vs45_pooled.mean(),
                                 vs45_daily=m.vs45_daily.mean(),vs45_sparse=m.vs45_sparse12.mean(),
                                 eligible=ref.eligible,alternative=ref.alternative))
    result,detail = [],[]
    for args in COMPARISONS:
        r,d = paired(*args)
        result.append(r)
        detail.extend(d)
    for name,rows in [("all_models",overview),("paired",result),("paired_folds",detail)]:
        table = pd.DataFrame(rows)
        table.to_csv(OUT/(name+".csv"),index=False,float_format="%.12g",lineterminator="\n")
        if name=="paired":
            print(table.iloc[:,:9].round(7).to_string(index=False))
    seed_rows = []
    for period in PRIMARY:
        origin,first,last = TRAIN[period]
        with np.load(f"outputs/v21/{period}.npz") as f:
            y = f["label"].astype(float)
            date = f["date"]
        with np.load(f"outputs/v49/scores_{origin}_{first}.npz") as scores:
            for name in ("set","set_prior","off","off_prior"):
                raw = np.load(f"outputs/v49/seeds_{name}_{origin}_{first}.npy")
                np.testing.assert_allclose(expit(raw.mean(0)),scores[name],atol=1e-12,rtol=0)
                for seed,score in zip((42,117),raw):
                    metrics = ev.block_metrics(y,date,score)[0]
                    seed_rows.append(dict(period=period,model=name,seed=seed,**metrics))
    seed = pd.DataFrame(seed_rows)
    seed.to_csv(OUT/"seeds.csv",index=False,float_format="%.12g",lineterminator="\n")
    print(seed.groupby(["model","seed"])[["pooled","daily","sparse12"]].mean().round(6).to_string())


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
