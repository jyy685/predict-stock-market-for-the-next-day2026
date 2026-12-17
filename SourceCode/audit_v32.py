"""V32 integrity audit and Train-only decomposition into date-order changes."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

import amplitude_v32 as a
import inference_v32 as interface
import evaluate_v32 as review
import market_evaluation as ev
from review_v24 import TRAIN, sha


def eq(x,y,tol=1e-8):
    np.testing.assert_allclose(x,y,rtol=0,atol=tol)


def reproduce(origin,first,last,day,data):
    model = interface.restore(origin)
    x = data.loc[first:last,a.INPUT]
    forecast = model.predict(x)
    for k in ("v","u","BA","BZA","shift","shift_shared","legacy"):
        eq(forecast[k],day[k],2e-8)
    return day["shift"].to_numpy()


def order_changes(period,dates,y,raw,shift,fold):
    days,n = np.unique(dates,return_counts=True)
    idx = dates-days[0]
    bounds = np.r_[0,n.cumsum()]
    score = raw+shift[idx]
    pos = np.bincount(idx,weights=y)
    pairs = np.outer(pos,n-pos)
    truth = pos/n
    level = np.bincount(idx,weights=raw)/n
    wins = ev.compare_matrix(y,raw,bounds)
    diff = ev.compare_matrix(y,score,bounds)-wins
    np.testing.assert_array_equal(diff.diagonal(),0)
    eq(roc_auc_score(y,score),fold.pooled)
    eq(diff.sum()/pairs.sum(),fold.gain_pooled)
    eq(np.mean((truth>.5)==(level+shift>0)),fold.accuracy)
    i,j = np.triu_indices(len(n),1)
    true_diff = truth[i]-truth[j]
    old = np.sign((level[i]-level[j])*true_diff)
    moved = level+shift
    new = np.sign((moved[i]-moved[j])*true_diff)
    changed = new-old
    cross = (diff[i,j]+diff[j,i])/pairs.sum()
    cells = []
    for group,mask in [("improved",changed>0),("worsened",changed<0),("unchanged",changed==0)]:
        cells.append(dict(period=period,group=group,date_pairs=mask.sum(),
                          far_date_pairs=np.sum(mask&(j-i>=12)),
                          fixed_date_pairs=np.sum(mask&((j-i)%12==0)),
                          gain_contribution=cross[mask].sum()))
    eq(sum(row["gain_contribution"] for row in cells),fold.gain_pooled)
    phases = []
    for k in range(12):
        sel = np.flatnonzero((days-days[0])%12==k)
        ix = np.ix_(sel,sel)
        denom = pairs[ix].sum()
        phases.append(dict(period=period,phase=k,first=days[sel].min(),n_days=len(sel),
                           original=wins[ix].sum()/denom,gain=diff[ix].sum()/denom))
    eq(np.mean([row["gain"] for row in phases]),fold.gain_sparse12)
    return cells,phases


def audit():
    record = json.loads(a.RECORD.read_text(encoding="utf8"))
    lock = a.CACHE/"train_lock.json"
    assert sha(lock)==record["lock_sha256"]
    settings = json.loads(lock.read_text(encoding="utf8"))
    assert settings["code"]==record["code_sha256"] and settings["results"]==record["table_sha256"]
    for name,digest in settings["code"].items():
        assert sha(name)==digest
    for name,digest in settings["results"].items():
        assert sha(a.ROOT/name)==digest
    get = lambda name:pd.read_csv(a.ROOT/(name+".csv"))
    daily,folds,summary,fake = [get(f) for f in ("daily","folds","summary","placebo")]
    assert set(daily.period)==set(folds.period)==set(TRAIN)
    assert daily.date_enc.max()<=249 and not record["validation"]
    assert len(fake)==len(review.PRIMARY)*a.REPS
    calc,_,checks = review.aggregate(folds,fake)
    assert checks==record["checks"]==settings["criteria"]
    assert all(checks.values())==record["train_pass"]
    cols = ["gain_pooled","gain_sparse12","gain_far","gain_four","shift_sparse12","wins","fixed","harmed"]
    eq(calc[cols],summary[cols])
    s = summary.set_index("model")
    # These were already reported as controls in V30 and V25.
    eq(s.loc["BA",["gain_pooled","gain_sparse12","frozen_sparse12"]].to_numpy(float),
       [.011934,.020987,-.002108],5.1e-7)
    old = pd.read_csv("Results/V25/train.csv").set_index("model").loc["only_three"]
    for before,current in [("rolling","pooled"),("sparse","sparse12"),("distant","far")]:
        eq(s.loc["legacy",current]-s.loc["V21",current],old[before],1e-9)
    # Exact legacy values matter for tied empirical ranks. Use the archived raw
    # columns at source precision and only Train labels for score verification.
    data = get("features").set_index("date_enc")
    precise = pd.read_parquet("outputs/market_v5/daily.parquet",columns=a.Z,use_threads=False,
                              filters=[("date_enc",">=",0),("date_enc","<=",249)])
    eq(data[a.Z],precise)
    data[a.Z] = precise
    keys = pd.read_parquet("Train.parquet",columns=a.KEYS+["label"],use_threads=False)
    keys = keys.sort_values(a.KEYS[:2]).reset_index(drop=True)
    y = keys.groupby("date_enc").label.mean()
    orders,phases = [],[]
    for period,(origin,first,last) in TRAIN.items():
        day = daily.loc[daily.period==period].set_index("date_enc")
        tab = folds.loc[folds.period==period].set_index("model")
        np.testing.assert_array_equal(day.index,np.arange(first,last+1))
        eq(day.rate,y.loc[day.index])
        assert (tab.fit_end==origin-2).all()
        eq(tab.loc[tab.index.str.startswith("V21"),"daily"],tab.loc["V21","daily"])
        change = reproduce(origin,first,last,day,data)
        rows,detail = order_changes(period,*review.chronology(period,keys),change,tab.loc[review.MAIN])
        orders.extend(rows)
        phases.extend(detail)
    for rows,filename in [(orders,"date_order.csv"),(phases,"phases.csv")]:
        pd.DataFrame(rows).to_csv(a.ROOT/filename,index=False,float_format="%.12f",lineterminator="\n")
    print("V32 verified",len(folds),"fold-model records,",len(fake),"null draws across windows,",
          len(orders),"date-order groups and",len(phases),"fixed-step phases.")


if __name__=="__main__":
    with threadpool_limits(limits=2):
        audit()
