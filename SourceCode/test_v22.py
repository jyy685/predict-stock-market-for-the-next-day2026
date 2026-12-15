"""Audit the archived V22 tables. No holdout forecast is recomputed."""
import os
for variable in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[variable] = "2"

import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from features_v22 import OUT,CACHE,MANIFEST,WINDOWS,ROLL,OFFSET
from train_v22 import hashes,audit_train
from evaluation_v22 import METRICS


def table(key):
    return pd.read_csv(OUT/f"{key}.csv")


def run():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for k in ("frozen_hash","before_holdout"):
        if hashes([Path(x) for x in manifest[k]])!=manifest[k]:
            raise AssertionError("A frozen input has changed")
    assert manifest["reference"]=="V21" and not manifest["uses_test"]
    audit_train(pd.read_pickle(CACHE/"train_days.pkl"))
    folds = table("folds")
    summary = table("summary").set_index("model")
    raw = pd.concat([table("train_scores"),table("holdout_scores")],ignore_index=True)
    cells = pd.concat([table("train_cells"),table("holdout_cells")],ignore_index=True)
    assert len(folds)==9*20 and not folds.duplicated(["model","period"]).any()
    assert len(raw)==475 and not raw.duplicated(["date_enc","period"]).any()
    assert len(summary)==20 and set(folds.period)==set(WINDOWS)
    for key,(k,a,b) in WINDOWS.items():
        block = folds[folds.period==key]
        rows = raw[raw.period==key]
        fitted = cells[cells.period==key]
        assert (block.train_end==k-2).all() and (fitted.train_end==k-2).all()
        assert (block["first"]==a).all() and (block["last"]==b).all()
        assert fitted.n.sum()==k-1 and fitted.train_end.max()<=248
        np.testing.assert_array_equal(rows.date_enc,np.arange(a,b+1))
        score_cols = rows.filter(regex="^change_")
        assert score_cols.shape[1]==8 and np.isfinite(score_cols.to_numpy()).all()
        assert score_cols.abs().to_numpy().max()<=.08000000001
        assert (block.loc[block.family=="independent","daily"]==.5).all()
        assert (block.loc[block.family=="shift","delta_daily"].abs()<1e-11).all()
        own = block[block.model=="V21"].iloc[0]
        for col in METRICS:
            np.testing.assert_allclose(block[col]-own[col],block["delta_"+col],atol=1e-10,rtol=0)
    for model,row in summary.iterrows():
        block = folds[folds.model==model].set_index("period")
        g = block.loc[list(ROLL)]
        for col in METRICS:
            np.testing.assert_allclose(g[col].mean(),row[col],atol=1e-10,rtol=0)
            for k in ("offset_225","validation"):
                np.testing.assert_allclose(block.loc[k,col],row[k+"_"+col],atol=1e-10,rtol=0)
        np.testing.assert_allclose(block.loc[list(OFFSET),"delta_pooled"].mean(),row.offset,atol=1e-10,rtol=0)
    for name,n in (("Train",794935),("Validation",79904)):
        daily = table(name+"_days")
        assert daily.n.sum()==n and (daily.eligible==daily.usable+daily.flat+daily.conflicts).all()
        assert daily.single_class.sum()==0
        assert daily.filter(regex="^max_").to_numpy().max()<=2e-5
    shuffled = table("placebo")
    assert (shuffled.loc[shuffled.test=="turn_shuffle","n"]==100).all()
    assert (shuffled.loc[shuffled.test=="circular","n"]==49).all()
    sparse = table("sparse")
    assert len(sparse)==18 and (sparse.n==5000).all() and (sparse.fit_end==48).all()
    assert set(summary.index[summary.passes])==set(manifest["retained"])
    assert set(summary.index[summary.train_screen])==set(manifest["screened"])
    print("V22 checked. 180 fold rows, 475 daily forecasts, nine time windows, archived V21 comparisons.")
    print("Cutoffs, immutable training inputs, unchanged daily rankings, matched controls and sparse draws passed.")


if __name__=="__main__":
    with threadpool_limits(limits=2):
        run()
