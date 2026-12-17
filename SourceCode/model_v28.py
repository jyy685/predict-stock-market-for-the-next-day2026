"""预先定义的事件方向与相似市场状态条件均值。输入只有当天截面汇总。"""
import numpy as np
import pandas as pd

from events_v28 import TRAIN

METHODS = ("retention","count","global","grid","smooth","pseudo08")
VISIBLE = ["breadth","median_range"] + [
    f"{level}_{side}_{item}"
    for level in ("p10","p08")
    for side in ("u","d")
    for item in (("n","k","grid","grid_k","continuous") if level=="p10" else ("n","k"))
]


def observed(x,method,side):
    key = ("p08" if method=="pseudo08" else "p10")+"_"+side
    n = x[key+("_grid" if method=="grid" else "_n")].to_numpy(float)
    suffix = {"grid":"_grid_k","smooth":"_continuous"}.get(method,"_k")
    k = x[key+suffix].to_numpy(float)
    if ((k<0)|(k>n+1.e-9)).any():
        raise ValueError("K must lie between 0 and N")
    return n,k


def thresholds(x):
    q = np.quantile(x.breadth,[.25,.50,.75])
    mid = float(x.median_range.median())
    if np.diff(q).min()<=0:
        raise ValueError("Historical breadth must have distinct quartiles")
    return q,mid


def cells(x,q,mid):
    index = np.searchsorted(q,x.breadth.to_numpy(),side="right")
    return index*2+(x.median_range.to_numpy()>=mid)


def prior(n,k,group):
    # Each side has a separate waiting count parameter of five. An empty cell
    # uses the long-term mean. No current or future dates enter these estimates.
    w = n/(n+5.)
    y = k/(n+5.)
    if w.sum()<=0:
        raise ValueError("Missing fit history")
    theta = y.sum()/w.sum()
    mass = np.bincount(group,weights=w,minlength=8)
    hits = np.bincount(group,weights=y,minlength=8)
    p = (hits+5.*theta)/(mass+5.)
    return theta,p,mass


def fit_predict(history,obs,key):
    if key not in TRAIN:
        raise ValueError("Unqualified period")
    origin,start,end = TRAIN[key]
    if (not np.array_equal(history.index,np.arange(origin-1)) or
            not np.array_equal(obs.index,np.arange(start,end+1)) or
            history.index.max()>249 or history.index.max()>start-2):
        raise ValueError("History must end by the origin minus two")
    for x in (history,obs):
        if (list(x)!=VISIBLE or not np.isfinite(x.to_numpy()).all()
                or (x.median_range<0).any() or not x.breadth.between(0.,1.).all()):
            raise ValueError("Expected only approved same-day aggregates")
    q,mid = thresholds(history)
    group = cells(history,q,mid)
    now = cells(obs,q,mid)
    values = dict(breadth=obs.breadth.to_numpy(),median_range=obs.median_range.to_numpy(),cell=now)
    fits,scores,changes = [],{},{}
    for tag in METHODS:
        if tag=="count":
            u,ku = observed(obs,tag,"u")
            v,kv = observed(obs,tag,"d")
            score = (ku-kv)/(u+v+10.)
            shift = .08*score
        else:
            score = np.zeros(len(obs))
            for side,sign in (("u",1.),("d",-1.)):
                n,k = observed(history,tag,side)
                theta,p,mass = prior(n,k,group)
                if tag=="global":
                    p.fill(theta)
                for c in range(8):
                    fits.append(dict(period=key,model=tag,side=side,cell=c,
                                     fit_end=int(history.index[-1]),q1=q[0],q2=q[1],q3=q[2],
                                     range_mid=mid,days=int((group==c).sum()),
                                     weight=mass[c],global_rate=theta,expected=p[c]))
                num,hit = observed(obs,tag,side)
                contrast = (hit-num*p[now])/(num+5.)
                score += sign*contrast
                if tag=="retention":
                    values.update({side+"_n":num,side+"_k":hit,side+"_prior":p[now],
                                   side+"_residual":contrast})
            shift = .08*np.tanh(4.*score)
        scores[tag] = score
        changes[tag] = shift
        values["score_"+tag] = score
        values["change_"+tag] = shift
    if np.abs(list(changes.values())).max()>.08+1e-12:
        raise ValueError("Unbounded common shift")
    daily = pd.DataFrame(values,index=obs.index).reset_index()
    return scores,changes,daily,pd.DataFrame(fits)
