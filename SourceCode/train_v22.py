"""Build the historical training audit, fit V22 and freeze it before validation."""
import os
for variable in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[variable] = "2"

from hashlib import sha256
from pathlib import Path
import json
import sys
from importlib.metadata import version

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from features_v22 import OUT,CACHE,MANIFEST,SEED,ROLL,OFFSET,XCOLS,build,save
from evaluation_v22 import window,summarize,null_summary
from model_v22 import fit_predict


def hashes(files):
    return {path.as_posix():sha256(path.read_bytes()).hexdigest() for path in files}


def compare_days(all_days):
    """Visible alignment groups. Outcomes are added only in reporting."""
    results = []
    sets = [(key,g) for key,g in all_days.groupby("period",sort=False)]
    for label,keys in (("rolling",ROLL),("offset",OFFSET)):
        g = all_days[all_days.period.isin(keys)]
        if len(g):
            sets.append((label,g))
    for key,frame in sets:
        for tag,col in [("all",np.ones(len(frame),int)),("net_align",frame.aligned),
                        ("price_align",frame.price_agrees),("turn_align",frame.turn_agrees),
                        ("agreement",frame.price_turn_same),("activity",frame.activity_factor>=1.),
                        ("price_turn",2*frame.price_agrees+frame.turn_agrees)]:
            for k,g in frame.groupby(col):
                results.append(dict(period=key,group=tag,level=int(k),n=len(g),
                                    hit=g.continued.mean(),signed_next=g.signed_next.mean(),
                                    base_hit=g.q0.mean(),excess_hit=g.excess_hit.mean(),
                                    brier_prior=g.prior_brier.mean(),brier_post=g.conditional_brier.mean(),
                                    **{x:g[x].mean() for x in ("breadth","low_recover","high_fade",
                                                              "up_giveback","down_repair","one_tick_share")}))
    return pd.DataFrame(results)


def audit_train(days):
    ref = days.loc[:98]
    obs = days.loc[100:149,XCOLS]
    for old,new,origin in [(days.loc[:99],obs,100),(ref,obs.assign(rate=.5),100),
                           (ref,obs.assign(sample_id=0),100),(ref,obs.assign(date_enc=1),100),
                           (ref,obs.rename(index={100:99}),100)]:
        try:
            fit_predict(old,new,origin)
        except ValueError:
            continue
        raise AssertionError("An invalid forecasting window was accepted")
    full = fit_predict(ref,obs,100)
    alone = fit_predict(ref,obs.iloc[[17]],100)
    for part in (0,1):
        for key in alone[part]:
            np.testing.assert_allclose(full[part][key][17],alone[part][key][0],rtol=0,atol=1e-12)
    # Early training cut for the sparse-date diagnostic.
    fit_predict(days.loc[:48],days.loc[50:249,XCOLS],50)
    assert np.array_equal(days.usable+days.conflicts+days.flat,days.eligible)


def run():
    days,null,dates,labels = build("Train")
    days.to_pickle(CACHE/"train_days.pkl")
    audit_train(days)
    print("Train: price, grid, flag and cutoff controls verified",flush=True)
    blocks,detail,heads,sims,neg = [],[],[],{},{}
    for key in (*ROLL,"frozen",*OFFSET):
        rows,raw,fit,sim,ctrl = window(key,days,dates,labels,null=null)
        blocks.extend(rows)
        detail.append(raw)
        heads.append(fit)
        sims.update(sim)
        if ctrl:
            neg[key] = ctrl
        print(key,"verified",flush=True)
    raw = pd.concat(detail,ignore_index=True)
    folds = pd.DataFrame(blocks)
    summary = summarize(folds,sims)
    groups = compare_days(raw)
    nulls = null_summary(neg)
    save(folds,"train_folds.csv")
    save(raw,"train_scores.csv")
    save(summary,"train_summary.csv")
    save(groups,"train_groups.csv")
    save(pd.concat(heads,ignore_index=True),"train_cells.csv")
    save(nulls,"placebo.csv")
    np.savez_compressed(CACHE/"rolling_draws.npz",**{k+"_"+tag:v for (k,tag),v in sims.items()})
    sources = [Path("SourceCode")/f"{name}_v22.py" for name in ("features","model","evaluation","train")]
    extra = [OUT/"protocol.md",OUT/"input_audit.md",OUT/"agreement_protocol.md",
             OUT/"train_summary.csv",OUT/"train_folds.csv",
             OUT/"train_scores.csv",OUT/"placebo.csv",CACHE/"train_days.pkl",CACHE/"Train_audit.npz"]
    document = dict(seed=SEED,train_days=len(days),train_rows=len(labels),uses_test=False,
                    allowed_train_last=249,train_stage_fit_max=198,reference="V21",
                    python=sys.version.split()[0],packages={k:version(k) for k in
                    ("numpy","pandas","scipy","scikit-learn","pyarrow","threadpoolctl")},
                    frozen_hash=hashes(sources+extra),
                    hypotheses=["intraday balance", "matched turnover confirmation"],
                    after_initial_screen=["relative price and turnover agreement","sign only benchmark"],
                    screened=summary.loc[summary.train_screen,"model"].tolist(),
                    development=json.loads(summary.to_json(orient="records",double_precision=12)))
    MANIFEST.parent.mkdir(exist_ok=True)
    text = json.dumps(document,indent=2,ensure_ascii=False,allow_nan=False)+"\n"
    (CACHE/"training_manifest.json").write_text(text,encoding="utf-8")
    MANIFEST.write_text(text,encoding="utf-8")
    print(summary[["model","pooled","delta_pooled","delta_sparse12","delta_long12","four","frozen_sparse",
                   "offset","offset_long","train_screen"]].round(6).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=2):
        run()
