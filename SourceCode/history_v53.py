"""Retrospective agreement and spacing sensitivity. No leaderboard score enters a fit."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
import formula_v50 as f
import pair_scores_v36 as old

OUT = Path("Results/V53")


def audit():
    archive = pd.read_csv(old.OUT/"replication.csv")
    main = archive[archive.window.isin(f.PRIMARY)]
    assert main.groupby("model").public.nunique().eq(1).all()
    wide = main.groupby("model")[["public","auc","sparse","daily"]].mean()
    for key in ["validation","frozen"]:
        wide[key] = archive[archive.window==key].set_index("model").auc
    f.save(wide.loc[list(old.NAMES)].reset_index(),OUT/"archive.csv")
    rows = []
    for cohort,names in [("all",old.NAMES),("without_12_21",old.OLD)]:
        a = wide.loc[list(names)]
        i,j = np.triu_indices(len(a),1)
        for k in a.columns[1:]:
            def delta(x):
                v = x.to_numpy()
                return v[i]-v[j]
            ties = abs(delta(a[k]))<=1e-9
            correct = (delta(a[k])*delta(a.public)>0)&~ties
            rows.append(dict(cohort=cohort,metric=k,n=len(a),rho=spearmanr(a[k].round(9),a.public).statistic,
                             correct=correct.sum(),ties=ties.sum(),pairs=len(i),winner=a[k].idxmax(),
                             winner_public=a.public[a[k].idxmax()]))
    f.save(rows,OUT/"agreement.csv")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    return wide


def spaced(table,step):
    n = len(table.days)
    phase = np.eye(step)[np.arange(n)%step].T
    fixed = np.arange(18)[:,None]+step*np.arange(3)
    assert fixed.max()<n
    lag = abs(np.subtract.outer(table.days,table.days))==step
    den = f.ev.quadratic(phase,table.den)
    return np.column_stack([[np.mean(f.ev.quadratic(phase,w)/den) for w in table.wins],
                             table.samples(fixed).mean(0),table.wins[:,lag].sum(1)/table.den[lag].sum()])


def sensitivity(wide):
    names = list(old.NAMES)+["V52_D"]
    rows = []
    for period in f.PRIMARY:
        data = old.panel(period)
        with np.load(f"outputs/v52/cells/{period}.npz") as z:
            np.testing.assert_array_equal(z["pairs"],data.den)
            t = old.Table(data.days,np.concatenate([data.wins,z["dispersion"][None]]),data.den)
        for step in range(8,17):
            for name,(phase,triple,lag) in zip(names,spaced(t,step),strict=True):
                rows.append(dict(period=period,model=name,step=step,phase=phase,triple=triple,lag=lag))
    all_rows = pd.DataFrame(rows)
    f.save(rows,OUT/"spacing_folds.csv")
    angles = all_rows.groupby(["step","model"])[["phase","triple","lag"]].mean()
    np.testing.assert_allclose(angles.loc[12].phase[wide.index],wide["sparse"],atol=1e-9,rtol=0)
    summary = []
    for step in range(8,17):
        tab = angles.loc[step]
        delta = tab.loc["V52_D"]-tab.loc["V21"]
        summary.append(dict(step=step,**delta.to_dict(),
                     rho_phase=spearmanr(tab.loc[wide.index].phase,wide.public).statistic,
                     rho_triple=spearmanr(tab.loc[wide.index].triple,wide.public).statistic))
    f.save(summary,OUT/"spacing.csv")
    print(pd.DataFrame(summary).round(5).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        sensitivity(audit())
