"""V22. Two signed price paths and a conditional continuation frequency estimator."""
import numpy as np
import pandas as pd

from features_v22 import XCOLS

SIGNED = ("late", "turn", "mix", "joint", "unscaled")
SHIFT = (*SIGNED,"conditional","sign_only","agreement")
PSEUDO_RANK = 16.
PSEUDO_HIT = 20.


def cdf(x, reference):
    arr = np.sort(np.asarray(reference,dtype=float))
    if not len(arr):
        raise ValueError("Empty empirical distribution")
    return .5*(np.searchsorted(arr,x,"left")+np.searchsorted(arr,x,"right"))/len(arr)


def stratify(b, cuts):
    side = (b>.5).astype(int)
    strength = abs(b-.5)>=np.asarray(cuts)[side]
    return 2*side+strength.astype(int)


def rank_within(values, ref, state, ref_state):
    global_p = cdf(values,ref)
    p = global_p.copy()
    for k in range(4):
        sel = state==k
        sample = ref[ref_state==k]
        if not len(sample) or not sel.any():
            continue
        p[sel] = (len(sample)*cdf(values[sel],sample)+PSEUDO_RANK*global_p[sel]) / (
            len(sample)+PSEUDO_RANK)
    return 2.*p-1.


def price_scores(obs, ref, cuts):
    """All ranks use the same historical prefix, including for a one-day query."""
    state = stratify(obs.breadth.to_numpy(),cuts)
    labels = stratify(ref.breadth.to_numpy(),cuts)
    values = {}
    for field in ("late","turn","unscaled"):
        values[field] = rank_within(obs[field].to_numpy(),ref[field].to_numpy(),state,labels)
    values["mix"] = .5*(values["late"]+values["turn"])
    factor = .5+cdf(obs.activity.to_numpy(),ref.activity.to_numpy())
    values["joint"] = factor*values["mix"]
    return values,state,factor


def fit_predict(history, obs, origin):
    if (set(obs)!=set(XCOLS) or "rate" not in history or not np.isfinite(obs.to_numpy()).all()
            or history.index.max()>min(origin-2,249) or obs.index.min()<origin or obs.index.max()>274
            or not obs.index.is_unique or not history.index.is_unique
            or not history.index.is_monotonic_increasing or not obs.index.is_monotonic_increasing):
        raise ValueError("V22 accepts historical training labels and label-free observations only")
    ref = history[XCOLS]
    breadth = ref.breadth.to_numpy()
    cuts = [np.median(abs(breadth[(breadth>.5)==up]-.5)) for up in (False,True)]
    if not np.isfinite(cuts).all():
        raise ValueError("Empty majority side in training history")
    reference, state, _ = price_scores(ref,ref,cuts)
    score, group, factor = price_scores(obs,ref,cuts)
    side = np.where(breadth>.5,1.,-1.)
    future_side = np.where(obs.breadth.to_numpy()>.5,1.,-1.)
    p = history.rate.to_numpy()
    hit = ((side>0)==(p>.5)).astype(float)
    aligned = side*reference["mix"]>0
    observed_agreement = future_side*score["mix"]>0
    baseline = np.empty(4)
    post = np.empty((4,2))
    fit = []
    for k in range(4):
        m = state==k
        baseline[k] = hit[m].mean() if m.any() else hit.mean()
        for j in (0,1):
            mk = m&(aligned==j)
            n = int(mk.sum())
            post[k,j] = (hit[mk].sum()+PSEUDO_HIT*baseline[k]) / (n+PSEUDO_HIT)
            fit.append(dict(origin=origin,train_end=int(history.index.max()),cell=k,
                            side="up" if k>=2 else "down",amplitude_cut=cuts[k//2],aligned=j,
                            n=n,tally=int(hit[mk].sum()),prior=baseline[k],posterior=post[k,j]))
    q0 = baseline[group]
    q1 = post[group,observed_agreement.astype(int)]
    amp = np.mean(np.abs(p-.5))
    p0 = .5+future_side*(2*q0-1)*amp
    p1 = .5+future_side*(2*q1-1)*amp
    market = dict(breadth=obs.breadth.to_numpy(), state=p0,**score,conditional=p1)
    changes = {name:np.clip(.08*score[name],-.08,.08) for name in SIGNED}
    changes["conditional"] = np.clip(2*(p1-p0),-.08,.08)
    # Post-screen interaction registered in Results/V22/agreement_protocol.md.
    market["sign_only"] = future_side
    market["agreement"] = future_side*np.where(score["late"]*score["turn"]>0,1.,-1.)
    changes["sign_only"] = .08*market["sign_only"]
    changes["agreement"] = .08*market["agreement"]
    detail = pd.DataFrame(dict(date_enc=obs.index,cell=group,
                               aligned=observed_agreement.astype(int),
                               price_agrees=(score["late"]*future_side>0).astype(int),
                               turn_agrees=(score["turn"]*future_side>0).astype(int),
                               price_turn_same=(score["late"]*score["turn"]>0).astype(int),
                               activity_factor=factor,q0=q0,q1=q1,
                               **market,**{"change_"+k:v for k,v in changes.items()}))
    return market,changes,detail,pd.DataFrame(fit)


def null_turn(history,obs,origin,draws,actual):
    """Refit the conditional turnover ranks for every within-cell permutation."""
    if origin>200 or obs.index.max()>249 or history.index.max()>origin-2:
        raise ValueError("Placebos are restricted to historical training windows")
    z = history.breadth.to_numpy()
    cuts = [np.median(abs(z[(z>.5)==up]-.5)) for up in (False,True)]
    training = stratify(z,cuts)
    target = stratify(obs.breadth.to_numpy(),cuts)
    placebos = np.stack([rank_within(f[obs.index],f[history.index],target,training) for f in draws.T])
    joint = (placebos+actual.late.to_numpy()[None,:])*.5*actual.activity_factor.to_numpy()[None,:]
    side = np.where(obs.breadth.to_numpy()>.5,1.,-1.)
    agreement = np.where(placebos*actual.late.to_numpy()[None,:]>0,1.,-1.)*side[None,:]
    return {"turn":placebos, "joint":joint, "agreement":agreement}
