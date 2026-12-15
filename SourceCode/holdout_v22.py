"""Single held-out assessment of the frozen V22 variants, including the mixed final offset."""
import os
for variable in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[variable] = "2"

from pathlib import Path
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from dispersion_v12 import SEED as PARENT_SEED
from market_evaluation import block_metrics, quadratic
from stress_v14 import sample_dates

from features_v22 import OUT,CACHE,MANIFEST,XCOLS,build,save
from train_v22 import hashes,compare_days
from evaluation_v22 import window,historical,METRICS
from model_v22 import fit_predict
from groups_v22 import uncertainty


def sparse(days,dates,y):
    old,d,labels = historical("early",dates,y)
    signals,shift,_,_ = fit_predict(days.loc[:48],days.loc[50:274,XCOLS],50)
    idx = d-50
    raw = {"V21":old}
    raw.update({"V21+"+k:old+v[idx] for k,v in shift.items()})
    rng = np.random.default_rng(PARENT_SEED+321)
    schedules = {}
    for name,n,k in [("train16",200,16),("historical18",225,18)]:
        schedule = sample_dates(rng,n,k,5000,5)[0]
        masks = np.zeros((len(schedule),225))
        masks[np.arange(len(schedule))[:,None],schedule] = 1.
        assert schedule.max()<n and np.diff(schedule,axis=1).min()>=12
        schedules[name] = masks
    baseline,rows = {},[]
    for tag,s in raw.items():
        _,wins,pairs,_,auc = block_metrics(labels,d,s)
        if tag=="V21":
            reference = auc
        np.testing.assert_allclose(auc,reference,atol=1e-12,rtol=0)
        for name,masks in schedules.items():
            value = quadratic(masks,wins)/quadratic(masks,pairs)
            if tag=="V21":
                baseline[name] = value
            delta = value-baseline[name]
            rows.append(dict(panel=name,model=tag,fit_end=48,n=len(delta),mean_auc=value.mean(),
                             delta=delta.mean(),wins=(delta>0).mean(),median=np.median(delta),
                             q05=np.quantile(delta,.05),q95=np.quantile(delta,.95)))
        print("Sparse histories",tag,flush=True)
    return pd.DataFrame(rows)


def run():
    record = json.loads((CACHE/"training_manifest.json").read_text(encoding="utf-8"))
    if hashes([Path(k) for k in record["frozen_hash"]])!=record["frozen_hash"]:
        raise ValueError("Training freeze and active code differ")
    other = [OUT/"decision.md",OUT/"diagnostics.md",OUT/"spacing.csv",OUT/"adjusted_contrasts.csv",
             OUT/"train_contrasts.csv",Path("SourceCode/groups_v22.py"),Path("SourceCode/mechanism_v22.py"),
             Path("SourceCode/holdout_v22.py")]
    record["before_holdout"] = hashes(other)
    training = pd.read_pickle(CACHE/"train_days.pkl")
    with np.load(CACHE/"Train_audit.npz") as cache:
        past_dates,past_y = cache["dates"],cache["label"]
    validation,_,vd,vy = build("Validation")
    days = pd.concat([training,validation],axis=0,verify_integrity=True)
    dates,y = np.r_[past_dates,vd],np.r_[past_y,vy]
    np.testing.assert_array_equal(days.index,np.arange(275))
    scored,all_days,settings = [],[],[]
    for key in ("validation","offset_225"):
        rows,day,cells,_,_ = window(key,days,dates,y)
        scored.extend(rows)
        all_days.append(day)
        settings.append(cells)
        print(key,"verified",flush=True)
    holdout = pd.DataFrame(scored)
    daily = pd.concat(all_days,ignore_index=True)
    save(holdout,"holdout_folds.csv")
    save(daily,"holdout_scores.csv")
    save(pd.concat(settings,ignore_index=True),"holdout_cells.csv")
    save(compare_days(daily),"holdout_groups.csv")
    save(uncertainty(daily),"holdout_contrasts.csv")
    simulation = sparse(days,dates,y)
    save(simulation,"sparse.csv")
    summary = pd.read_csv(OUT/"train_summary.csv").set_index("model")
    for key in ("validation","offset_225"):
        block = holdout[holdout.period==key].set_index("model")
        keys = METRICS+["delta_"+k for k in METRICS]
        summary = summary.join(block[keys].add_prefix(key+"_"))
    summary["passes"] = summary.train_screen & (summary.validation_delta_pooled>0)
    if summary[["validation_delta_pooled","offset_225_delta_pooled"]].isna().any().any():
        raise ValueError("Missing historical model")
    save(summary,"summary.csv",index=True)
    save(pd.concat([pd.read_csv(OUT/"train_folds.csv"),holdout],ignore_index=True),"folds.csv")
    record.update(validation_fit_max=248,last_offset_fit_max=223,early_fit_max=48,
                  validation_rows=len(vd),validation_dates=len(validation),
                  retained=summary[summary.passes].index.to_list(),
                  holdout=json.loads(holdout.to_json(orient="records",double_precision=12)),
                  sparse=json.loads(simulation.to_json(orient="records",double_precision=12)))
    MANIFEST.write_text(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    print(summary[["validation_pooled","validation_delta_pooled","validation_delta_sparse12",
                   "offset_225_delta_pooled","passes"]].round(6).to_string())


if __name__=="__main__":
    with threadpool_limits(limits=2):
        run()
