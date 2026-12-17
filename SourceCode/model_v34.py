"""前缀内市场日配对。评估期日期相互独立，不使用股票标签拟合。"""
import numpy as np
import pandas as pd

from calibrate_v34 import TRAIN, REPS
from style_v34 import XCOLS

CANDIDATES = ("A","J")
METHODS = (*CANDIDATES,"raw","all4")


def signed_ranks(ref,values):
    ordered = np.sort(ref)
    left = np.searchsorted(ordered,values,side="left")
    right = np.searchsorted(ordered,values,side="right")
    return (left+right)/len(ordered)-1.


def controls(history,obs):
    p = history.momentum.to_numpy()
    def build(z):
        b = z.breadth.to_numpy()
        return np.column_stack([np.ones(len(z)),b,abs(b-.5),z.avg_prior.to_numpy(),
                                signed_ranks(p,z.momentum.to_numpy()),z.complete.to_numpy()])
    train,future = build(history),build(obs)
    if np.linalg.matrix_rank(train)<train.shape[1]:
        raise ValueError("Singular daily control design")
    return train,future


def matched_dates(history):
    b = history.breadth.to_numpy()
    p = history.momentum.to_numpy()
    mask = ((abs(np.subtract.outer(b,b))<=.1)&(abs(np.subtract.outer(p,p))<=.05))
    i,j = np.nonzero(np.triu(mask,k=5))
    if len(i)<30:
        raise ValueError("Not enough comparable training dates")
    return i,j


def project(x_train,x_test,design,expected,pairs):
    """Return both residuals and the shrunk slope on approved training day pairs."""
    a,b = design
    hist = signed_ranks(x_train,x_train)
    pred = signed_ranks(x_train,x_test)
    coef = np.linalg.lstsq(a,hist,rcond=None)[0]
    h = hist-a@coef
    r = pred-b@coef
    err = np.max(np.abs(a.T@h))/len(h)
    if err>1.e-9:
        raise ValueError("Daily control projection did not converge")
    i,j = pairs
    x = h[i]-h[j]
    y = expected[i]-expected[j]
    if x@x<1.e-10:
        raise ValueError("Unidentified slope")
    slope = .5*(x@y)/(x@x)
    day_score = slope*r
    shift = np.clip(2.*day_score,-.08,.08)
    return dict(day_score=day_score,shift=shift,residual=r,train_residual=h,coef=coef,
                slope=slope,orthogonality=err)


def augmented(design,a_train,a_test):
    return (np.column_stack((design[0],signed_ranks(a_train,a_train))),
            np.column_stack((design[1],signed_ranks(a_train,a_test))))


def validate(history,future,target,key):
    if key not in TRAIN:
        raise ValueError("Only historical training windows are enabled")
    origin,a,b = TRAIN[key]
    if (not np.array_equal(history.index,np.arange(origin-1)) or not history.index.equals(target.index)
            or not np.array_equal(future.index,np.arange(a,b+1)) or history.index.max()>249
            or history.index.max()>a-2 or target.name!="rate" or not target.between(0.,1.).all()):
        raise ValueError("Mismatched target, origin or date range")
    for z in (history,future):
        if (list(z)!=XCOLS or not np.isfinite(z.to_numpy()).all() or
                not z[["breadth","avg_prior","complete"]].apply(lambda s:s.between(0.,1.).all()).all()):
            raise ValueError("Only approved daily style fields are permitted")


def fit_predict(history,future,target,key,noise=None):
    validate(history,future,target,key)
    design = controls(history,future)
    pairs = matched_dates(history)
    y = target.to_numpy()
    independent,shifts,details,parameters = {},{},future.copy(),[]
    for name in METHODS:
        x = design if name!="J" else augmented(design,history.A.to_numpy(),future.A.to_numpy())
        result = project(history[name].to_numpy(),future[name].to_numpy(),x,y,pairs)
        independent[name] = result["day_score"]
        shifts[name] = result["shift"]
        details["residual_"+name] = result["residual"]
        details["score_"+name] = result["day_score"]
        details["change_"+name] = result["shift"]
        params = dict(period=key,model=name,fit_end=history.index[-1],days=len(history),
                      pairs=len(pairs[0]),pairs_days=len(np.unique(np.r_[*pairs])),
                      slope=result["slope"],projection_error=result["orthogonality"],
                      shift_std=np.std(shifts[name]),clipped=int((abs(shifts[name])>=.08).sum()))
        params.update({"coef_"+c:v for c,v in zip(
            ("constant","breadth","abs","avg_prior","P_rank","coverage","A_rank"),result["coef"])})
        parameters.append(params)
    for name in CANDIDATES:
        independent["direct_"+name] = future[name].to_numpy()
    placebo = {}
    if noise is not None:
        train_draws,evaluation_draws = noise
        if train_draws.shape!=(len(history),REPS,2) or evaluation_draws.shape!=(len(future),REPS,2):
            raise ValueError("Mismatched within-cell null arrays")
        for j,name in enumerate(CANDIDATES):
            terms = []
            for i in range(REPS):
                x = design if name=="A" else augmented(design,train_draws[:,i,0],evaluation_draws[:,i,0])
                terms.append(project(train_draws[:,i,j],evaluation_draws[:,i,j],x,y,pairs)["shift"])
            placebo[name] = np.stack(terms)
    return independent,shifts,details.reset_index(),pd.DataFrame(parameters),placebo
