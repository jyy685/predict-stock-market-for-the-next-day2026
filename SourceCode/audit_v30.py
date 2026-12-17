"""Reconcile archived V30 numbers and refit the orthogonal terms independently."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

import concentration_v30 as c
import evaluate_v30 as review
from review_v24 import PRIMARY, TRAIN, sha


def eq(a,b,tol=1e-8):
    np.testing.assert_allclose(a,b,rtol=0,atol=tol)


def summarize_matches(matches):
    output = []
    for (period,stage), g in matches.groupby(["period","stage"]):
        dates = np.r_[g.high,g.low]
        assert len(dates)==len(np.unique(dates))
        _, first, last = TRAIN[str(period)]
        assert dates.min()>=first and dates.max()<=last
        assert g.high_z.min()>=.25 and g.low_z.max()<=-.25
        assert (g.high_z-g.low_z).min()>=.75-1e-9
        for k,m in [("breadth",.05),("flat_share",.03),("A",.25),("S",.20)]:
            if k=="S" and stage=="S":
                continue
            assert g["gap_"+k].max()<=m+1e-9
        eq(g.high_rate-g.low_rate,g.difference)
        eq(g.sign*g.difference,g.signed_gap)
        output.append(dict(period=period,stage=stage,n=len(g),far=g.far.sum(),hits=g.hit.sum(),
                           mean_diff=g.difference.mean(),signed_diff=g.signed_gap.mean(),
                           gap_breadth=g.gap_breadth.mean(),gap_A=g.gap_A.mean(),gap_S=g.gap_S.mean()))
    return pd.DataFrame(output)


def diagnostics(period,origin,full,y,daily):
    prior = full.loc[:origin-2]
    target = y.loc[:origin-2]
    forecast = full.loc[daily.index]
    rows = []
    for stage in ["S","C"]:
        b = c.BASE+["A"]+(["S"] if stage=="C" else [])
        x = np.column_stack([np.ones(len(prior)), prior[b]])
        w = np.linalg.lstsq(x,prior[stage].to_numpy(),rcond=None)[0]
        resid = prior[stage].to_numpy()-x@w
        z = resid/np.std(resid)
        beta = np.dot(z,target-target.mean())/(2*len(z))
        test_z = (forecast[stage].to_numpy()-w[0]-forecast[b].to_numpy()@w[1:])/np.std(resid)
        eq(test_z,daily["z"+stage],2e-7)
        eq(test_z*beta,daily["d"+stage],1e-8)
        drop = 1-np.var(resid)/np.var(prior[stage])
        rows.append(dict(period=period,stage=stage,n_fit=len(prior),n_evaluated=len(daily),
                         fit_end=prior.index.max(),r2_control=drop,beta=beta,forecast_z_std=test_z.std(),
                         forecast_corr=np.corrcoef(test_z,daily.rate)[0,1],
                         shift_std=daily["shift_"+stage].std(ddof=0),
                         clipped_share=np.mean(abs(daily["shift_"+stage])>=c.CAP-1e-9)))
    return rows


def audit():
    record = json.loads(review.RECORD.read_text(encoding="utf8"))
    for f,digest in record["code_sha256"].items():
        assert sha(f)==digest
    for f,digest in record["table_sha256"].items():
        assert sha(review.OUT/f)==digest
    assert sha(review.CACHE/"train_placebo.npz")==record["null_sha256"]
    read = lambda name:pd.read_csv(review.OUT/(name+".csv"))
    x = read("features").set_index("date_enc")
    np.testing.assert_array_equal(x.index,np.arange(250))
    eq(x[["missing","unknown","clipped","inconsistent","rising","falling","flat"]].sum(axis=1),x.n)
    eq(np.log(x.total_up/x.total_down),x.log_count+x.S)
    for k in ("up","down"):
        eq(x["pair_"+k],x["mean_"+k]*(1-x["gini_"+k]))
    eq(np.log(x.pair_up/x.pair_down),x.S+x.C,1e-7)
    with np.load(review.CACHE/"train_placebo.npz") as d:
        assert d["values"].shape==(250,c.REPS,2)
        assert np.isfinite(d["values"]).all()
        np.testing.assert_array_equal(d["dates"],x.index)
    folds,summary,daily,fake = [read(name) for name in ("folds","summary","daily","placebo")]
    assert len(fake)==4*len(PRIMARY)*c.REPS
    assert (fake.groupby(["model","draw"]).size()==len(PRIMARY)).all()
    assert set(fake.period.astype(str))==set(PRIMARY)
    assert set(daily.period)==set(folds.period)==set(TRAIN)
    assert set(summary.loc[summary.train_pass,"model"])==set(record["train_pass"])
    assert not record["validation"] and daily.date_enc.max()<=249
    calc,_ = review.aggregate(folds, fake)
    for k in ["gain_pooled","gain_sparse12","gain_far","shift_pooled","shift_far","gain_four",
              "frozen_sparse12","wins","sparse_wins","train_pass"]:
        eq(calc[k].to_numpy(float),summary[k].to_numpy(float))
    keys = pd.read_parquet("Train.parquet",columns=c.KEYS+["label"],use_threads=False)
    keys = keys.sort_values(c.KEYS[:2]).reset_index(drop=True)
    y = keys.groupby("date_enc").label.mean()
    eq(x.n,keys.groupby("date_enc").size())
    extra = []
    for name,(origin,first,last) in TRAIN.items():
        date, truth, base = review.aligned(name,origin,first,last,keys)
        day = daily.loc[daily.period==name].set_index("date_enc")
        tab = folds.loc[folds.period==name].set_index("model")
        np.testing.assert_array_equal(day.index,np.arange(first,last+1))
        eq(day.rate,y.loc[first:last])
        assert (tab.fit_end==origin-2).all() and (tab.days==last-first+1).all()
        eq(tab.loc[["raw","B","BA","BAS","BASC"],"daily"],.5)
        eq(tab.loc[tab.index.str.startswith("V21"),"daily"],tab.loc["V21","daily"])
        for stage in ("S","C","SC"):
            score = base+day["shift_"+stage].to_numpy()[date-first]
            # Saved shifts have ten decimal places. No ties within a day can change.
            eq(roc_auc_score(truth,score),tab.loc["V21_"+stage,"pooled"],1e-8)
        for key in ("raw","B","BA","BAS","BASC"):
            score = day[key].to_numpy()[date-first]
            eq(roc_auc_score(truth,score),tab.loc[key,"pooled"],1e-9)
        extra.extend(diagnostics(name,origin,x,y,day))
    pairs = summarize_matches(read("matches"))
    for frame,name in [(pairs,"matched_summary.csv"),(pd.DataFrame(extra),"diagnostics.csv")]:
        frame.to_csv(review.OUT/name,index=False,lineterminator="\n",float_format="%.10f")
    print("V30 verified:",len(folds),"fold-model rows,",len(fake),"placebo rows,",
          int(pairs.n.sum()),"matches, disjoint within each stage and window.")


if __name__=="__main__":
    with threadpool_limits(limits=2):
        audit()
