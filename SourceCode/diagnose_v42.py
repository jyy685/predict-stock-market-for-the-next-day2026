"""Exploratory decompositions. Targets are used for measurement only."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import evaluate_v42 as v
import snapshots_v42 as s


def scale(x):
    return (x-x.mean())/max(1e-12,x.std())


def isolate(base,gnn,r):
    """Daily stock term swap, common cross-section width for all hybrid scores."""
    z = scale(gnn)
    rank = scale(rankdata(r))
    orthogonal = scale(z-rank*(rank@z/len(z)))
    return {
        "V21":base,
        "G":gnn,
        "V21_level_G_rank":base.mean()+base.std()*z,
        "G_level_V21_rank":gnn.mean()+base-base.mean(),
        "G_level_G_rank_fixedwidth":gnn.mean()+base.std()*z,
        "G_orthogonal_return":gnn.mean()+gnn.std()*orthogonal,
        "today_return":r,
    }


def daily_auc(y,x):
    a = rankdata(x)
    n = y.sum()
    return (a@y-n*(n+1)/2)/n/(len(y)-n)


def run():
    keys,valid = v.read()
    arrays = s.files()
    rows,details = [],[]
    for period,(origin,first,last) in v.ORIGINS.items():
        d,y,ref = v.aligned(period,origin,first,last,keys)
        g = v.predictions("G",origin,first,last,valid).mean(0)
        r = arrays["features"][first:last+1,:,12][valid[first:last+1]].astype(float)
        byday = []
        preds = {}
        for day in range(first,last+1):
            a,b = np.searchsorted(d,[day,day+1])
            sel = slice(a,b)
            h = isolate(ref[sel],g[sel],r[sel])
            norm = {k:scale(rankdata(x)) for k,x in h.items()}
            diag = dict(period=period,date_enc=day,g_ret=np.mean(norm["G"]*norm["today_return"]),
                        v21_ret=np.mean(norm["V21"]*norm["today_return"]),
                        g_v21=np.mean(norm["G"]*norm["V21"]),next_rate=y[sel].mean(),
                        ret_target=np.mean(norm["today_return"]*scale(y[sel])))
            for name,x in h.items():
                preds.setdefault(name,[]).append(x)
                diag[name] = daily_auc(y[sel],x)
            details.append(diag)
            byday.append(diag)
        df = pd.DataFrame(byday)
        for name,groups in preds.items():
            score = np.concatenate(groups)
            phase = (d-first)%12
            sparse = np.mean([roc_auc_score(y[phase==i],score[phase==i]) for i in range(12)])
            rows.append(dict(period=period,model=name,pooled=roc_auc_score(y,score),sparse12=sparse,
                             daily=df[name].mean(),days_above_half=(df[name]>.5).sum(),days=len(df)))
    v.save(rows,"swap")
    v.save(details,"regime_daily")
    report = pd.DataFrame(rows)
    daily = pd.DataFrame(details)
    print(report[report.period.isin(v.MAIN)].groupby("model")[["pooled","daily","sparse12"]].mean())
    print(report[report.period=="validation"].to_string(index=False))
    summary = daily.groupby("period")[["g_ret","v21_ret","g_v21","ret_target","today_return","G","G_orthogonal_return"]].mean()
    print(summary.to_string())
    v.save(summary.reset_index(),"regime")
    old = pd.read_csv(s.OUT/"folds.csv")
    for name in ("G","V21"):
        a = old[old.model==name].set_index("period")
        b = report[report.model==name].set_index("period")
        cols = ["pooled","daily","sparse12"]
        np.testing.assert_allclose(a[cols],b.loc[a.index,cols],rtol=0,atol=1e-9)
    gates = pd.read_csv(s.OUT/"gates.csv")
    gates = gates[gates.date_enc<gates.origin+50]
    gate = gates[gates.date_enc<250].groupby("model")[["own",*s.LAYERS]].mean()
    v.save(gate.reset_index(),"gates_rolling")


if __name__=="__main__":
    run()
