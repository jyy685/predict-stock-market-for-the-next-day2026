"""Independent invariants for the complete V17 historical report. Run after the three stages."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name] = "2"

import json
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from analogue_v17 import forecast, neighbours
from features_v17 import PERIODS, ROLL, RESULT, MANIFEST, VISIBLE, load
from offset_v17 import OFFSETS
from support_v17 import pooled


def reject(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("Invalid input was accepted")


def read(name):
    return pd.read_csv(RESULT/(name+".csv"))


def audit():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert manifest["validation"] and manifest["rows"] == 874839
    for path,digest in manifest["sha256"].items():
        assert sha256(Path(path).read_bytes()).hexdigest() == digest, path
    data, _ = load(True,save_cache=False)
    fit, folds, nearest, summary = [read(k) for k in ("fit","folds","neighbours","summary")]
    support, offsets = read("support_folds"),read("offset_folds")
    assert len(folds)==5*28 and len(summary)==28 and len(support)==20 and len(offsets)==21
    assert set(folds.period)==set(PERIODS)
    train = data.loc[:98]
    visible = data.loc[100:149,VISIBLE]
    reject(lambda:forecast(data.loc[:99],visible,100))
    reject(lambda:forecast(train,visible.assign(label=0),100))
    reject(lambda:forecast(train,visible.assign(date_enc=0),100))
    reject(lambda:neighbours(data.loc[:95,VISIBLE],visible,"today",8,None))
    reject(lambda:forecast(data.loc[:250],data.loc[252:274,VISIBLE],252))
    daily = read("daily")
    # Check all standalone scores with direct weighted ROC AUC, including phase groups.
    for key,(origin,first,last) in PERIODS.items():
        meta = fit[fit.period==key].iloc[0]
        assert meta.train_end==origin-2 and meta.library_end==min(origin-2,first-6)
        assert meta.single_class_days==0 and meta.days==last-first+1
        samples = nearest[nearest.period==key]
        assert samples.neighbour.max()<=meta.library_end
        assert (samples.neighbour+6<=samples.date_enc).all()
        for _,g in samples.groupby(["date_enc","model"]):
            assert (np.diff(np.sort(g.neighbour))>=6).all()
            np.testing.assert_allclose(g.weight.sum(),1-g.fallback.iloc[0],rtol=0,atol=1e-8)
        history = data.loc[:origin-2]
        obs = data.loc[first:last,VISIBLE]
        full = forecast(history,obs,origin,controls_null=False,block_start=first)[0]
        sparse_obs = obs.iloc[[-1]]
        alone = forecast(history,sparse_obs,origin,controls_null=False,block_start=first)[0]
        for name, values in alone.items():
            if name != "random":
                np.testing.assert_allclose(values[0],full[name][-1],rtol=0,atol=1e-12)
        block = daily[daily.period==key]
        np.testing.assert_array_equal(block.date_enc,np.arange(first,last+1))
        sub = data.loc[first:last]
        p, q = sub.positives.to_numpy(),(sub.n-sub.positives).to_numpy()
        weights = np.stack([p,q],axis=1)
        classes = np.tile([1,0],(len(p),1))
        for name, vals in full.items():
            np.testing.assert_allclose(vals,block[name],rtol=0,atol=1e-9)
            x = np.repeat(vals[:,None],2,axis=1)
            def auc(i):
                return roc_auc_score(classes[i].ravel(),x[i].ravel(),sample_weight=weights[i].ravel())
            ref = folds[(folds.period==key)&(folds.model==name)].iloc[0]
            np.testing.assert_allclose([auc(slice(None)),
                                        np.mean([auc(slice(k,None,12)) for k in range(12)])],
                                       [ref.pooled,ref.sparse12],rtol=0,atol=1e-9)
    combined = pd.concat([folds,support,offsets],ignore_index=True)
    assert combined.loc[combined.family=="shift","delta_daily"].abs().max()<=1e-11
    assert (combined.loc[combined.family=="standalone","daily"]==.5).all()
    assert set(offsets.period)=={f"offset_{k}" for k in OFFSETS}
    for artifact in ("summary","support_summary"):
        table = read(artifact)
        for _, r in table.iterrows():
            f = combined[(combined.period.isin(ROLL))&(combined.model==r.model)]
            for metric in ["pooled","cross","daily","sparse12","four"]:
                np.testing.assert_allclose(f[metric].mean(),r[metric],rtol=0,atol=1e-9)
    y = np.array([0, 1, 0, 1, 1, 1])
    s = np.array([[1., 1., 2., 2., 3., 3.],[.2]*6])
    np.testing.assert_allclose(pooled(y,s),[roc_auc_score(y,v) for v in s],rtol=0,atol=1e-12)
    for artifact in ("paired_null","offset_placebos"):
        assert (read(artifact).draws==200).all()
    print("V17 checked: 5 periods, 3 offset windows, 181 fold rows, all retrieval windows disjoint.")
    print("Standalone scores, tied AUC, held-out inputs, label boundaries and code hashes verified.")


if __name__=="__main__":
    with threadpool_limits(limits=2):
        audit()
