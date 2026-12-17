"""Audit the V54 direct regressor as a stand-alone forecast. Run from repo root."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import formula_v50 as f
from explore_v54 import SEED, FIELDS, design
from retrieval_v65 import metrics

OUT = Path("Results/V66")
MODELS = dict(direct=FIELDS, noDP=FIELDS[2:], noDPbreadth=FIELDS[3:],
              breadth=["breadth"], DP=FIELDS[:2])
assert FIELDS[:3] == ["D","P","breadth"]


def predict(history, y, q, seed):
    assert history.index.max() <= q.index.min()-2 and len(history)==len(y)
    a, b = design(history,history), design(history,q)
    scores = {}
    for name, fields in MODELS.items():
        cols = [FIELDS.index(k) for k in fields]
        model = ExtraTreesRegressor(n_estimators=128,max_depth=4,min_samples_leaf=6,
                                    random_state=seed,n_jobs=1).fit(a[:,cols],y)
        ref = model.predict(a[:,cols])
        scores[name] = ((model.predict(b[:,cols])-ref.mean())/ref.std()).clip(-3,3)
    scores["reversal"] = -q.breadth.to_numpy()
    return pd.DataFrame(scores, index=q.index)


def evaluate(pred, keys, period, seed):
    actual = keys.groupby("date_enc").label.agg(["sum","size"]).loc[pred.index]
    part = keys[keys.date_enc.isin(pred.index)]
    assert np.isfinite(pred.to_numpy()).all()
    rows = []
    for name in pred:
        m = metrics(pred[name].to_numpy(),actual["sum"].to_numpy(),actual["size"].to_numpy())
        np.testing.assert_allclose(m["auc"],roc_auc_score(part.label,part.date_enc.map(pred[name])),atol=1e-12,rtol=0)
        rows.append(dict(period=period,seed=seed,name=name,**m))
    return rows


def run():
    keys,x,y,_ = f.inputs()
    archived = pd.read_csv("Results/V54/daily.csv").set_index(["period","date_enc"])
    rows, days = [], []
    for tag in f.PRIMARY+f.SHIFTS+["frozen"]:
        origin,a,b = f.TRAIN[tag]
        for seed in range(SEED,SEED+3):
            pred = predict(x.iloc[:origin-1],y[:origin-1],x.loc[a:b],seed)
            if seed==SEED:
                np.testing.assert_allclose(pred.direct,archived.loc[tag].loc[pred.index,"direct"],rtol=0,atol=1e-10)
            rows.extend(evaluate(pred,keys,tag,seed))
            days.append(pred.reset_index().assign(period=tag,seed=seed,fit_end=origin-2))
    folds = pd.DataFrame(rows)
    summary = []
    for (name,seed),g in folds.groupby(["name","seed"]):
        t = g.set_index("period")
        main = t.loc[f.PRIMARY]
        summary.append(dict(name=name,seed=seed,**main.auc.to_dict(),auc=main.auc.mean(),
                            fixed12=main.fixed12.mean(),far=main.far.mean(),
                            shift=t.loc[f.SHIFTS].auc.mean(),frozen=t.loc["frozen","auc"]))
    s = pd.DataFrame(summary)
    f.save(folds,OUT/"folds.csv")
    f.save(s,OUT/"summary.csv")
    f.save(pd.concat(days),OUT/"daily.csv")
    print(s.round(6).to_string(index=False))
    def passed(name):
        t = s[s.name==name].set_index("seed")
        return (t.loc[SEED,f.PRIMARY+["shift","frozen"]]>.5).all() and (t.auc>.5).all()
    if not (passed("direct") or passed("noDP")):
        return
    import overnight_v37 as v37
    aux,_,_,vk = v37.history("Validation",repeats=0)
    q = pd.read_parquet("outputs/market_v5/daily.parquet",columns=["date_enc"]+f.ATOM,
                        filters=[("date_enc",">=",250),("date_enc","<=",274)])
    if "date_enc" in q:
        q = q.set_index("date_enc")
    q = q.sort_index().join(aux[f.EXTRA],validate="1:1")
    np.testing.assert_array_equal(q.index,np.arange(250,275))
    assert np.isfinite(q.to_numpy()).all()
    pred = predict(x.iloc[:249],y[:249],q,SEED)
    val = pd.DataFrame(evaluate(pred,vk,"validation",SEED))
    f.save(pred.reset_index().assign(fit_end=248),OUT/"validation_daily.csv")
    f.save(val,OUT/"validation.csv")
    print(val.round(6).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()

