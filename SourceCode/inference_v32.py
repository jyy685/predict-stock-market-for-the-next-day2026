"""Historical V32 inference with frozen coefficients and unlabelled observations."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import amplitude_v32 as a
from review_v24 import TRAIN, sha


def locked():
    record = json.loads(a.RECORD.read_text(encoding="utf8"))
    lock = a.CACHE/"train_lock.json"
    if sha(lock)!=record["lock_sha256"]:
        raise ValueError("Training lock mismatch")
    archive = json.loads(lock.read_text(encoding="utf8"))
    for p,digest in archive["code"].items():
        if sha(Path(p))!=digest:
            raise ValueError(f"Training recipe changed: {p}")
    for f,digest in archive["results"].items():
        if sha(a.ROOT/f)!=digest:
            raise ValueError(f"Locked table changed: {f}")
    if archive["criteria"]!=record["checks"]:
        raise ValueError("Training criteria changed")
    return record


def restore(origin):
    """Reconstruct an archived model, without fitting. Display tables retain ten decimals."""
    locked()
    if origin not in {v[0] for v in TRAIN.values()}:
        raise ValueError("No locked model for the requested historical origin")
    coef = pd.read_csv(a.ROOT/"weights.csv")
    coef = coef.loc[coef.origin==origin]
    diag = pd.read_csv(a.ROOT/"diagnostics.csv")
    diag = diag.loc[diag.origin==origin].iloc[0]
    prior = pd.read_parquet("outputs/market_v5/daily.parquet",columns=a.Z,use_threads=False,
                            filters=[("date_enc",">=",0),("date_enc","<=",origin-2)])
    np.testing.assert_array_equal(prior.index,np.arange(origin-1))
    ref = tuple(np.sort(prior[name].to_numpy()) for name in a.Z)

    def part(label,names,key):
        tab = coef.loc[coef.source==label].set_index("role")
        if len(tab)!=4 or not (tab.fit_end==origin-2).all():
            raise ValueError("Incomplete saved coefficients")
        vec = lambda role:tab.loc[role,names].to_numpy(float)
        return a.Projection(vec("mean"),vec("scale"),vec("ridge"),tab.loc["ridge","intercept"],
                            np.r_[tab.loc["projection","intercept"],vec("projection")],
                            diag["sd_"+key],diag["beta_"+key])

    return a.Model(origin,ref,part("B",a.B,"u"),part("BZ",a.B+a.Z,"v"))


def features(raw):
    """Convert precisely one unlabelled snapshot to the ordered model columns."""
    if (set(raw)!=set(a.KEYS+a.RAW) or raw.empty or raw.shape[1]!=len(a.KEYS+a.RAW)
            or raw.date_enc.nunique()!=1 or raw[a.KEYS].isna().any().any()
            or raw.sample_id.duplicated().any() or raw.Stk_enc.duplicated().any()):
        raise ValueError("Expected a single unlabelled snapshot with unique keys")
    frame = raw.sort_values("Stk_enc")
    z = a.dispersion(frame[["date_enc",*a.RAW]])
    info = a.snapshot(frame[a.RAW])
    for k in [*a.B,"A"]:
        z[k] = info[k]
    return z[a.INPUT]


def predict_snapshot(model,raw,baseline):
    """Apply the prescribed daily shift to raw V21 scores keyed by sample_id."""
    day = features(raw)
    if (not isinstance(baseline,pd.Series) or baseline.index.name!="sample_id"
            or baseline.name!="V21" or not baseline.index.is_unique
            or len(baseline)!=len(raw) or not baseline.index.isin(raw.sample_id).all()):
        raise ValueError("Expected one raw V21 score for every sample_id in the snapshot")
    shift = model.predict(day)[["shift"]]
    scores = a.apply_shift(raw.date_enc.to_numpy(),baseline.reindex(raw.sample_id).to_numpy(),shift)
    return pd.Series(scores,index=pd.Index(raw.sample_id,name="sample_id"),name="V32")
