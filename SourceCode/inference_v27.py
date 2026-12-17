"""No-I/O V27 interfaces. Callers supply current features, Train-only sources, and the V21 score."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

import ordinal_v27 as model
import targets_v27 as tx

CHOICES = ("ordinal20", "binary20", "band20", "raw20")


@dataclass
class Predictor:
    method: str
    fitted: model.Fit


def fit(train_features, train_source, method="ordinal20"):
    """Fit a single predeclared branch using complete supplied Train snapshots.

    train_source must contain targets_v27.COLUMNS on 0..stop, stop <= 249.
    train_features must contain ordinal_v27.KEYS and INPUTS on 0..stop-1.
    Its optional last day is discarded, as is the terminal label in train_source.
    """
    if method not in CHOICES:
        raise ValueError("Unknown V27 branch")
    if model.FORBIDDEN.intersection(train_features):
        raise ValueError("No outcomes or raw targets in the feature panel")
    stop = int(train_source.date_enc.max())
    if not 40 <= stop <= 249 or train_features.date_enc.max() not in (stop-1,stop):
        raise ValueError("Train cutoff mismatch")
    source = train_source[tx.COLUMNS].sort_values(["date_enc","Stk_enc"]).reset_index(drop=True)
    history = (train_features.loc[train_features.date_enc<stop,model.KEYS+model.INPUTS]
               .sort_values(["date_enc","Stk_enc"]).reset_index(drop=True))
    model.guard(history)
    previous = source[source.date_enc<stop]
    for key in model.KEYS:
        np.testing.assert_array_equal(history[key],previous[key])
    if method == "ordinal20":
        result = model.fit(history,source,stop,compare=False)
        if not result.ordinal:
            raise ValueError("No usable forward ordering")
        return Predictor(method,result)
    targets, _, audit = tx.calculate(source, stop)
    if method=="band20":
        strata = model.band(history.v_change_rank)
        branches = tuple(model.classifier(history.loc[strata==b,model.INPUTS],
                                          previous.date_enc.to_numpy()[strata==b],
                                          previous.label.to_numpy(np.int8)[strata==b]) for b in range(3))
        return Predictor(method,model.Fit(stop,(),(),None,{},branches,audit))
    if not audit["proxy_eligible"]:
        raise ValueError("Matched training rows unavailable")
    idx = pd.Index(history.sample_id).get_indexer(targets.sample_id)
    if (idx < 0).any() or np.any(np.diff(idx)<=0):
        raise ValueError("Missing or unordered training row")
    x = history.iloc[idx][model.INPUTS]
    dates = targets.date_enc.to_numpy()
    if method=="raw20":
        heads = model.experts(x,dates,targets.raw_rank.to_numpy())
        return Predictor(method,model.Fit(stop,heads,(),None,{},(),audit))
    estimator = model.classifier(x,dates,targets.label.to_numpy(np.int8))
    return Predictor(method,model.Fit(stop,(),(),estimator,{},(),audit))


def apply(predictor, obs, baseline):
    """Apply to complete independent snapshots, in any row order. Input base is uncalibrated."""
    if model.FORBIDDEN.intersection(obs):
        raise ValueError("Outcomes or raw forward fields are not accepted")
    if (len(obs)==0 or obs.date_enc.min()<predictor.fitted.stop+2
            or np.asarray(baseline).shape!=(len(obs),)):
        raise ValueError("Insufficient embargo or invalid score length")
    order = np.lexsort((obs.Stk_enc.to_numpy(),obs.date_enc.to_numpy()))
    frame = obs.iloc[order][model.KEYS+model.INPUTS]
    base = np.asarray(baseline,float)[order]
    if predictor.method == "binary20":
        model.guard(frame)
        dates = frame.date_enc.to_numpy()
        ids = np.unique(dates,return_inverse=True)[1]
        p = predictor.fitted.binary.predict_proba(frame[model.INPUTS],raw_score=True)
        scores = model.combine(base,dates,{"binary":model.within(p,ids)})["binary20"]
    else:
        scores = model.apply(predictor.fitted,frame,base)
    out = np.empty_like(scores)
    out[order] = scores
    return out
