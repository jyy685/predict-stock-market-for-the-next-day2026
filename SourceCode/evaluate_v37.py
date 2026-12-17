"""Train-only evaluation of the frozen V37 source-share mechanism."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import dispersion_v12 as dm
import market_evaluation as ev
import overnight_v37 as src
from evaluate_v30 import Block, FIELDS, market_wins
from evaluate_v32 import chronology, direction
from review_v24 import PRIMARY, SHIFTS, TRAIN, peak_mib, sha

MAIN = "V37"


def fit(origin,first,last,x,y):
    model = src.fit_prefix(origin,x.loc[:origin-2],y.loc[:origin-2])
    return model,model.predict(x.loc[first:last])


def diagnostic(period,model,data,pred,rate):
    p = model.projection
    obs = data.loc[pred.index]
    prior = data.loc[:model.origin-2]
    correlation = lambda u,v:float(np.corrcoef(u,v)[0,1])
    details = dict(period=period,origin=model.origin,fit_end=model.origin-2,n_fit=len(prior),
                   r_mean=prior.R.mean(),r_sd=prior.R.std(ddof=0),r_resid_sd=p.residual_sd,
                   r2=1-p.residual_sd**2/prior.R.var(ddof=0),beta=p.beta,
                   rho_source_v24=correlation(obs.R,obs.open_spread),
                   rho_resid_v24=correlation(pred.z_source,obs.open_spread),
                   rho_resid_target=correlation(pred.z_source,rate.loc[pred.index]),
                   forecast_z_mean=pred.z_source.mean(),forecast_z_sd=pred.z_source.std(ddof=0),
                   mean_shift=pred["shift"].mean(),capped=np.mean(abs(pred["shift"])>=src.MAX_SHIFT-1e-12))
    params = []
    for role,values,intercept in [("mean",p.center,0.),("scale",p.scale,0.),
                                  ("ridge",p.coeff,p.intercept),("projection",p.aux[1:],p.aux[0])]:
        params.append(dict(origin=model.origin,fit_end=model.origin-2,role=role,intercept=intercept,
                           **dict(zip(src.CONTROL,values,strict=True))))
    return details,params


def matched(period,frame,model,pred,y):
    pairs = src.matched(frame.loc[pred.index],pred.z_source)
    sign = float(np.sign(model.projection.beta))
    rows = []
    for pair in pairs:
        high,low = pair["high"],pair["low"]
        gap = float(y.loc[high]-y.loc[low])
        rows.append(dict(period=period,**pair,high_z=pred.z_source.loc[high],low_z=pred.z_source.loc[low],
                         high_R=frame.R[high],low_R=frame.R[low],far=abs(high-low)>=12,
                         high_rate=y.loc[high],low_rate=y.loc[low],difference=gap,sign=sign,
                         signed=sign*gap,hit=.5 if sign*gap==0 else float(sign*gap>0)))
    return rows


def fixed(period,block,delta):
    """All 12 phases and the exact contribution of fixed-step cross-day pairs."""
    rows = []
    for phase,weights in enumerate(block.phase):
        subset = np.flatnonzero(weights)
        ix = np.ix_(subset,subset)
        pairs = block.pairs[ix]
        diff = delta[ix]
        np.testing.assert_array_equal(diff.diagonal(),0)
        same = pairs.trace()
        cross = pairs.sum()-same
        rows.append(dict(period=period,phase=phase,days=len(subset),
                         start=block.days[subset[0]],n_dates=len(subset)*(len(subset)-1)//2,
                         numerator=diff.sum(),same_pairs=int(same),cross_pairs=int(cross),
                         gain=diff.sum()/pairs.sum(),cross_gain=diff.sum()/cross))
    detail = pd.DataFrame(rows)
    total = detail.numerator.sum()
    selected = int(detail.n_dates.sum())
    if len(block.days)==50 and selected!=80:
        raise ValueError("Unanticipated date coverage")
    info = dict(period=period,dates=len(block.days),fixed_pairs=selected,
                all_far=int(block.masks["far"].sum()//2),positive_phases=int((detail.gain>0).sum()),
                cross_weighted=total/detail.cross_pairs.sum(),
                full_weighted=total/(detail.cross_pairs+detail.same_pairs).sum(),
                cross_equal=detail.cross_gain.mean(),full_equal=detail.gain.mean())
    return info,rows


def run_scores(period,origin,block,pred,rate,independent=True):
    np.testing.assert_array_equal(block.days,pred.index)
    np.testing.assert_allclose(block.rate,rate.loc[pred.index],rtol=0,atol=1e-12)
    change = pred["shift"].to_numpy()
    if abs(change).max()>src.MAX_SHIFT+1e-12:
        raise ValueError("Daily shift exceeds bound")
    records = []
    comparisons = [("V21","V21",block.wins["V21"],block.level,block.level,None),
                   (MAIN,"V21",block.adjusted(change),block.level+change,block.level,change)]
    if independent:
        control = pred.control.to_numpy()-.5
        full = pred.augmented.to_numpy()-.5
        comparisons.extend([("reverse","V21",block.adjusted(-change),block.level-change,block.level,-change),
                            ("control","control",market_wins(control,block.pairs),control,control,None),
                            ("augmented","control",market_wins(full,block.pairs),full,control,None)])
    for name,ref,wins,level,other,delta in comparisons:
        row = block.compare(name,ref,wins,delta)
        records.append(dict(period=period,origin=origin,fit_end=origin-2,first=block.days[0],
                            last=block.days[-1],days=len(block.days),n_rows=len(block.y),
                            **row,**direction(level,block.rate,other)))
    gain = block.wins[MAIN]-block.wins["V21"]
    fixed_stats,phases = fixed(period,block,gain)
    np.testing.assert_allclose(fixed_stats["full_equal"],records[1]["gain_sparse12"],rtol=0,atol=1e-12)
    day = pred.assign(period=period,rate=block.rate,n=block.n,V21=block.level,V37=block.level+change,
                      was_correct=(block.level>0)==(block.rate>.5),
                      now_correct=(block.level+change>0)==(block.rate>.5))
    return records,fixed_stats,phases,day.reset_index()


def placebo(period,block,frame,rate,fake):
    origin,first,last = TRAIN[period]
    source = frame.copy()
    rows = []
    for k in range(src.REPS):
        source["R"] = fake[:,k]
        model,pred = fit(origin,first,last,source,rate)
        wins = block.adjusted(pred["shift"].to_numpy(),check=False)
        diff = wins-block.wins["V21"]
        values = block.measure(wins)
        four = ev.quadratic(block.four,diff)/block.four_den
        gains = {"gain_"+name:values[name]-block.stats["V21"][name]
                 for name in ("pooled","sparse12","far")}
        rows.append(dict(period=period,draw=k,beta=model.projection.beta,
                         gain_four=four.mean(),**gains))
    return rows


def aggregate(folds,fake):
    reference = fake.groupby("draw")[["gain_pooled","gain_far","gain_sparse12","gain_four"]].mean()
    if len(reference)!=src.REPS or not (fake.groupby("draw").size()==len(PRIMARY)).all():
        raise ValueError("Missing time-exchange placebo")
    records = []
    for name,data in folds.groupby("model",sort=False):
        by = data.set_index("period")
        m = by.loc[PRIMARY]
        fields = [*FIELDS,*["gain_"+k for k in FIELDS],"gain_four","positive_four","accuracy","rho"]
        row = dict(model=name,reference=m.reference.iloc[0],**m[fields].mean().to_dict(),
                   **{k:int(m[k].sum()) for k in ("correct","mistaken","fixed","harmed")},
                   min_loo=(m.gain_pooled.sum()+(m.min_loo-m.gain_pooled).min())/3,
                   max_loo=(m.gain_pooled.sum()+(m.max_loo-m.gain_pooled).max())/3)
        for key in ("pooled","far","four","sparse12"):
            metric = "gain_"+key
            row["wins_"+key] = int((m[metric]>1e-12).sum())
            row["shift_"+key] = by.loc[SHIFTS,metric].mean()
            if key!="four":
                row["frozen_"+key] = by.loc["frozen",metric]
            if name==MAIN:
                row["null_"+key] = reference[metric].median()
                row["beat_"+key] = int((row[metric]>reference[metric]).sum())
        records.append(row)
    table = pd.DataFrame(records).set_index("model")
    primary = table.loc[MAIN]
    values = {}
    for k in ("pooled","far","four"):
        values["gain_"+k] = primary["gain_"+k]
        values["wins_"+k] = primary["wins_"+k]-1
        values["shift_"+k] = primary["shift_"+k]
        if k!="four":
            values["frozen_"+k] = primary["frozen_"+k]
            values["null_"+k] = primary["beat_"+k]-src.REPS/2
    values["independent"] = table.loc["augmented","gain_pooled"]
    checks = {key:bool(np.isfinite(v) and v>1e-12) for key,v in values.items()}
    table["candidate"] = table.index==MAIN
    table["train_pass"] = table["candidate"] & all(checks.values())
    return table.reset_index(),reference.reset_index(),checks


def train():
    src.ROOT.mkdir(exist_ok=True,parents=True)
    src.CACHE.mkdir(exist_ok=True,parents=True)
    stamp = {str(p):sha(p) for p in [src.ROOT/"protocol.md",Path("SourceCode/overnight_v37.py"),
                                     Path("SourceCode/evaluate_v37.py")]}
    data,fake,rate,keys = src.history()
    frame = data[src.INPUT]
    np.savez_compressed(src.CACHE/"train_swaps.npz",R=fake,days=frame.index.to_numpy())
    prior = pd.read_csv("outputs/v24/train_folds.csv")
    records,controls,details,weights,matched_days,forecasts,phase_data,fixed_data = ([] for _ in range(8))
    for period,(origin,first,last) in TRAIN.items():
        model,pred = fit(origin,first,last,frame,rate)
        info,coeff = diagnostic(period,model,data,pred,rate)
        details.append(info)
        if period!="frozen":
            weights.extend(coeff)
        block = Block(*chronology(period,keys))
        old = prior.loc[(prior.model=="V21")&(prior.period==period)].iloc[0]
        for k in ["pooled","daily","sparse12","far"]:
            np.testing.assert_allclose(block.stats["V21"][k],old[k],rtol=0,atol=1e-9)
        rows,stats,phases,day = run_scores(period,origin,block,pred,rate)
        records.extend(rows)
        phase_data.extend(phases)
        fixed_data.append(stats)
        forecasts.append(day)
        if period in PRIMARY:
            matched_days.extend(matched(period,frame,model,pred,rate))
            controls.extend(placebo(period,block,frame,rate,fake))
        print("checked",period,"peak",peak_mib(),"MiB",flush=True)
    folds,swaps = pd.DataFrame(records),pd.DataFrame(controls)
    summary,reference,checks = aggregate(folds,swaps)
    tables = dict(features=data.reset_index(),daily=pd.concat(forecasts,ignore_index=True),
                  diagnostics=pd.DataFrame(details),weights=pd.DataFrame(weights),folds=folds,
                  fixed=pd.DataFrame(fixed_data),phases=pd.DataFrame(phase_data),
                  matches=pd.DataFrame(matched_days),swaps=swaps,swap_means=reference,summary=summary)
    digests = {}
    for name,table in tables.items():
        path = src.ROOT/(name+".csv")
        table.to_csv(path,index=False,float_format="%.14g",lineterminator="\n")
        digests[path.name] = sha(path)
    lock = dict(code=stamp,results=digests,swaps=sha(src.CACHE/"train_swaps.npz"),criteria=checks)
    dm.save_json(src.CACHE/"train_lock.json",lock)
    report = dict(candidate=MAIN,base="V21",train_pass=all(checks.values()),validation=False,
                  settings=dict(seed=src.SEED,reps=src.REPS,cap=src.MAX_SHIFT,inputs=src.INPUT,
                                ridge="number of days",train_windows=TRAIN),
                  checks=checks,peak_mib=peak_mib(),lock=sha(src.CACHE/"train_lock.json"),
                  summary=json.loads(summary.to_json(orient="records",double_precision=12)))
    dm.save_json(src.RECORD,report)
    print(summary[["model","gain_pooled","gain_far","gain_four","gain_sparse12","frozen_pooled",
                   "frozen_far","shift_pooled","shift_far","shift_four","beat_pooled","train_pass"]]
          .round(7).to_string(index=False))
    print("Prespecified decision",checks)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        train()
