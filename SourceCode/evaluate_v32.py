"""Prespecified train-only comparison of common amplitude and legacy dispersion."""
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

import amplitude_v32 as a
import dispersion_v12 as dm
import evaluate_v12 as v12
import market_evaluation as ev
from pair_market_v24 import aligned
from review_v24 import PRIMARY, SHIFTS, TRAIN, categories, peak_mib, sha

MAIN = "V21_extra"
MEASURES = ["pooled","daily","sparse12","cross","far","short","far_close","far_middle","far_large",
            "short_close","short_middle","short_large"]


def chronology(period, keys):
    origin, first, last = TRAIN[period]
    if keys.date_enc.max()>249 or last>249:
        raise ValueError("Train review cannot contain later dates")
    if period!="offset_225":
        return aligned(period,origin,first,last,keys)
    # The archive for this origin continues after Train. Decode its prefix only.
    rows = keys.loc[keys.date_enc.between(first,last)]
    previous = pd.read_parquet("outputs/v10/offset_225.parquet",columns=["sample_id","date_enc"],
                               filters=[("date_enc",">=",first),("date_enc","<=",last)],use_threads=False)
    for k in previous:
        np.testing.assert_array_equal(previous[k],rows[k])
    with ZipFile("outputs/v21/offset_225.npz") as archive:
        data = {}
        for k in ("date","label","V21"):
            with archive.open(k+".npy") as f:
                if np.lib.format.read_magic(f)!=(1,0):
                    raise ValueError("Unsupported NPY version")
                shape, order, dtype = np.lib.format.read_array_header_1_0(f)
                if len(shape)!=1 or shape[0]<len(rows) or order or dtype.kind not in "ifu":
                    raise ValueError("Unexpected forecast archive")
                data[k] = np.frombuffer(f.read(dtype.itemsize*len(rows)),dtype=dtype,count=len(rows))
    np.testing.assert_array_equal(data["date"],rows.date_enc)
    np.testing.assert_array_equal(data["label"],rows.label)
    return data["date"],data["label"].astype(float),data["V21"].astype(float)


def signed_null(rng, delta):
    return rng.choice([-1.,1.],size=(a.REPS,len(delta)))*np.asarray(delta)


def direction(level,truth,ref):
    actual = truth>.5
    now, was = (level>0)==actual,(ref>0)==actual
    return dict(correct=int(now.sum()),mistaken=int((~now).sum()),fixed=int((now&~was).sum()),
                harmed=int((~now&was).sum()),accuracy=now.mean(),rho=spearmanr(level,truth).statistic)


def info(model, x, forecast, target, period):
    prior = x.loc[:model.origin-2]
    current = x.loc[forecast.index]
    u,v = forecast.u.to_numpy(),forecast.v.to_numpy()
    y = target.loc[current.index].to_numpy()
    prior_a = prior.A.to_numpy()
    corr = lambda t:np.corrcoef(t,y)[0,1]
    metrics = dict(period=period,origin=model.origin,fit_end=model.origin-2,n_fit=len(prior),
                   n_forecast=len(current),mean_A=prior_a.mean(),sd_A=prior_a.std(),
                   sd_u=model.breadth.residual_sd,sd_v=model.conditional.residual_sd,
                   beta_u=model.breadth.beta,beta_v=model.conditional.beta,
                   explained_B=1-model.breadth.residual_sd**2/np.var(prior_a),
                   explained_BZ=1-model.conditional.residual_sd**2/np.var(prior_a),
                   partial_r2=1-(model.conditional.residual_sd/model.breadth.residual_sd)**2,
                   forecast_partial_r2=1-np.dot(v,v)/np.dot(u,u),
                   forecast_corr_u=corr(u),forecast_corr_v=corr(v),forecast_sd_u=u.std(),
                   forecast_sd_v=v.std(),corr_v_legacy=np.corrcoef(v,forecast.legacy)[0,1])
    params = []
    for name,fit,cols in [("B",model.breadth,a.B),("BZ",model.conditional,a.B+a.Z)]:
        for role, values, intercept in [("mean",fit.center,0.),("scale",fit.scale,0.),
                                         ("ridge",fit.coeff,fit.intercept),
                                         ("projection",fit.aux[1:],fit.aux[0])]:
            params.append(dict(origin=model.origin,fit_end=model.origin-2,source=name,
                               role=role,intercept=intercept,**dict(zip(cols,values,strict=True))))
    return metrics,params


def outcomes(period, origin, dates, truth, base, pred, rate, rng=None):
    days, n = np.unique(dates,return_counts=True)
    np.testing.assert_array_equal(days,pred.index)
    idx = dates-days[0]
    bounds = np.r_[0,n.cumsum()]
    y = np.bincount(idx,weights=truth)/n
    np.testing.assert_allclose(y,rate.loc[days],rtol=0,atol=1e-12)
    masks = categories(days,y)
    leave = np.ones((len(n),len(n)))-np.eye(len(n))
    four = v12.sparse_four() if len(n)==50 else None
    phase = np.eye(12)[(days-days[0])%12].T
    records, stats, matrices, levels, null = [], {}, {}, {}, []
    additive = {MAIN:pred["shift"].to_numpy(),"V21_breadth":pred.shift_breadth.to_numpy(),
                "V21_shared":pred.shift_shared.to_numpy(),"V21_reverse":-pred["shift"].to_numpy()}
    candidates = [("B","B"),("BA","B"),("legacy","B"),("BZ","B"),("BZA","BZ"),("V21","V21")]
    candidates.extend((name,"V21") for name in additive)
    for name,ref in candidates:
        if name==MAIN:
            score = a.apply_shift(dates,base,pred[["shift"]])
        elif name=="V21":
            score = base
        elif name in additive:
            score = base+additive[name][idx]
        else:
            score = pred[name].to_numpy()[idx]
        values,wins,pairs,level,same = ev.block_metrics(truth,dates,score)
        if name=="B":
            den = pairs.copy()
            del_den = ev.quadratic(leave,pairs)
            if four is not None:
                four_den = ev.quadratic(four,pairs)
        np.testing.assert_array_equal(pairs,den)
        if name=="V21":
            baseline_same = same
            base_dev = base-level[idx]
        elif name in additive:
            delta = additive[name]
            np.testing.assert_array_equal(same,baseline_same)
            np.testing.assert_allclose(level-levels["V21"],delta,atol=1e-10,rtol=0)
            np.testing.assert_allclose(score-level[idx],base_dev,atol=1e-10,rtol=0)
            values.update(shift_sd=delta.std(),shift_max=np.max(abs(delta)),
                          capped=np.mean(abs(delta)>=a.CAP-1e-12))
        else:
            np.testing.assert_array_equal(same,.5)
            if name!="legacy":
                level = level-.5
        for key,mask in masks.items():
            values[key] = wins[mask].sum()/pairs[mask].sum() if mask.any() else np.nan
        stats[name],matrices[name],levels[name] = values,wins,level
        diff = wins-matrices[ref]
        loo = ev.quadratic(leave,diff)/del_den
        row = dict(period=period,origin=origin,fit_end=origin-2,first=days[0],last=days[-1],
                   n_rows=len(dates),days=len(n),model=name,reference=ref,**values,
                   min_loo=loo.min(),max_loo=loo.max(),**direction(level,y,levels[ref]))
        row.update({"gain_"+k:values[k]-stats[ref][k] for k in MEASURES})
        if four is not None:
            gaps = ev.quadratic(four,diff)/four_den
            row.update(gain_four=gaps.mean(),positive_four=np.mean(gaps>1e-12))
        records.append(row)
    if rng is not None:
        for draw,change in enumerate(signed_null(rng,additive[MAIN])):
            wins = ev.compare_matrix(truth,base+change[idx],bounds)
            diff = wins-matrices["V21"]
            np.testing.assert_array_equal(diff.diagonal(),0)
            null.append(dict(period=period,draw=draw,gain_pooled=diff.sum()/pairs.sum(),
                             gain_sparse12=np.mean(ev.quadratic(phase,diff)/ev.quadratic(phase,pairs)),
                             gain_far=diff[masks["far"]].sum()/pairs[masks["far"]].sum()))
    day = pred.assign(period=period,n=n,rate=y,V21=levels["V21"],extra=levels[MAIN],
                      original_correct=(levels["V21"]>0)==(y>.5),extra_correct=(levels[MAIN]>0)==(y>.5))
    return records,null,day.reset_index()


def aggregate(folds, null):
    rows = []
    placebo = null.groupby("draw")[["gain_pooled","gain_sparse12","gain_far"]].mean()
    assert len(placebo)==a.REPS and (null.groupby("draw").size()==len(PRIMARY)).all()
    for name,g in folds.groupby("model",sort=False):
        t = g.set_index("period")
        m = t.loc[PRIMARY]
        fields = [*MEASURES,*["gain_"+k for k in MEASURES],"gain_four","positive_four","rho","accuracy"]
        r = dict(model=name,reference=m.reference.iloc[0],**m[fields].mean().to_dict(),
                 **{k:int(m[k].sum()) for k in ("correct","mistaken","fixed","harmed")},
                 wins=int((m.gain_pooled>1e-12).sum()),sparse_wins=int((m.gain_sparse12>1e-12).sum()),
                 far_wins=int((m.gain_far>1e-12).sum()),
                 min_loo=(m.gain_pooled.sum()+(m.min_loo-m.gain_pooled).min())/3,
                 max_loo=(m.gain_pooled.sum()+(m.max_loo-m.gain_pooled).max())/3)
        for key in ("pooled","sparse12","far"):
            r["frozen_"+key] = t.loc["frozen","gain_"+key]
            r["shift_"+key] = t.loc[SHIFTS,"gain_"+key].mean()
            if name==MAIN:
                r["null_"+key] = placebo["gain_"+key].median()
                r["beat_"+key] = int((r["gain_"+key]>placebo["gain_"+key]).sum())
        rows.append(r)
    table = pd.DataFrame(rows).set_index("model")
    m = table.loc[MAIN]
    checks = {k:m[k] for k in ["gain_pooled","gain_sparse12","gain_four","gain_far",
                                "frozen_sparse12","shift_pooled","shift_sparse12","shift_far"]}
    checks.update(independent=table.loc["BZA","gain_pooled"],wins=m.wins-1,sparse_wins=m.sparse_wins-1,
                  null_majority=m.beat_pooled-a.REPS/2)
    passed = {k:bool(np.isfinite(v) and v>1e-12) for k,v in checks.items()}
    table["candidate"] = table.index==MAIN
    table["train_pass"] = table["candidate"] & all(passed.values())
    return table.reset_index(),placebo.reset_index(),passed


def train():
    a.ROOT.mkdir(exist_ok=True,parents=True)
    a.CACHE.mkdir(exist_ok=True,parents=True)
    stamp = {str(p):sha(p) for p in [a.ROOT/"protocol.md",Path("SourceCode/amplitude_v32.py"),
                                      Path("SourceCode/evaluate_v32.py")]}
    data,rate,keys = a.history()
    frame = data[a.INPUT]
    rng = np.random.default_rng(a.SEED)
    records,null,forecasts,parameters,diagnostics = [],[],[],[],[]
    prior = pd.read_csv("outputs/v24/train_folds.csv")
    for period,(origin,first,last) in TRAIN.items():
        train_x,train_y = frame.loc[:origin-2],rate.loc[:origin-2]
        model = a.fit_prefix(origin,train_x,train_y)
        pred = model.predict(frame.loc[first:last])
        details,coeffs = info(model,frame,pred,rate,period)
        diagnostics.append(details)
        if period!="frozen":
            parameters.extend(coeffs)
        rows,fake,day = outcomes(period,origin,*chronology(period,keys),pred,rate,
                                 rng if period in PRIMARY else None)
        old = prior[(prior.model=="V21")&(prior.period==period)].iloc[0]
        current = next(r for r in rows if r["model"]=="V21")
        for key in ("pooled","daily","sparse12","far"):
            np.testing.assert_allclose(old[key],current[key],rtol=0,atol=1e-9)
        records.extend(rows)
        null.extend(fake)
        forecasts.append(day)
        print("verified",period,"peak",peak_mib(),"MiB",flush=True)
    folds,placebo = pd.DataFrame(records),pd.DataFrame(null)
    summary,draws,checks = aggregate(folds,placebo)
    tables = dict(features=data.reset_index(),folds=folds,placebo=placebo,placebo_means=draws,
                  diagnostics=pd.DataFrame(diagnostics),weights=pd.DataFrame(parameters),
                  daily=pd.concat(forecasts,ignore_index=True),summary=summary)
    digests = {}
    for name,frame in tables.items():
        filename = name+".csv"
        dm.save_csv(frame,filename,a.ROOT)
        digests[filename] = sha(a.ROOT/filename)
    dm.save_json(a.CACHE/"train_lock.json",dict(code=stamp,results=digests,criteria=checks))
    dm.save_json(a.RECORD,dict(code_sha256=stamp,table_sha256=digests,
                 lock_sha256=sha(a.CACHE/"train_lock.json"),seed=a.SEED,repetitions=a.REPS,
                 candidate=MAIN,reference="V21",inputs=a.INPUT,cap=a.CAP,ridge="alpha = n_days",
                 post_hoc_source="V30 amplitude control on the same Train dates",validation=False,
                 checks=checks,train_pass=all(checks.values()),train_windows=TRAIN,peak_mib=peak_mib(),
                 summary=json.loads(summary.to_json(orient="records",double_precision=12))))
    print(summary[["model","gain_pooled","gain_sparse12","gain_far","gain_four","frozen_sparse12",
                   "shift_pooled","shift_sparse12","shift_far","fixed","harmed","train_pass"]]
          .round(6).to_string(index=False))
    print("Prespecified checks",checks)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        train()
