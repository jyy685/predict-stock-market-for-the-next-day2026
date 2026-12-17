"""Regularized class-conditional Gaussian likelihoods, with equal date weights."""
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
import shared_v47 as data
from shared_v47 import v

NAMES = ["linear","quadratic","linear_stock","quadratic_stock"]


def fit(x,y,idx,quadratic):
    day_size = np.bincount(idx)
    if day_size.min()==0 or len(x)!=len(idx) or len(x)!=len(y) or not np.isin(y,[0,1]).all():
        raise ValueError("Non-contiguous days or invalid labels")
    w = 1./day_size[idx]
    prior,means,cov = [],[],[]
    for c in [0,1]:
        keep = y==c
        u = w[keep]
        prior.append(u.sum()/len(day_size))
        if not len(u):
            raise ValueError("One class is missing")
        u = u/u.sum()
        a = x[keep].astype(float)
        mu = u@a
        a -= mu
        means.append(mu)
        cov.append((a.T*u)@a)
    shared = prior[0]*cov[0]+prior[1]*cov[1]
    model = []
    for p,mu,raw in zip(prior,means,cov):
        mat = .2*raw+.8*shared if quadratic else shared
        mat = .65*mat+.35*np.diag(mat.diagonal())+1e-6*np.eye(len(mat))
        chol = np.linalg.cholesky(mat)
        model.append((mu,np.linalg.inv(chol),np.log(p)-np.log(chol.diagonal()).sum()))
    return model


def posterior(model,x):
    logs = []
    for mean,inv,constant in model:
        delta = (x-mean)@inv.T
        logs.append(constant-.5*np.sum(delta**2,axis=1))
    return expit(logs[1]-logs[0])


def build(keys,day,x):
    ranges = data.blocks(keys)
    y = keys.label.to_numpy()
    dates = keys.date_enc.to_numpy(int)
    models = {}
    def predict(origin,first,last):
        assert origin<=first
        cutoff = ranges[origin-2].stop
        sl = slice(ranges[first].start,ranges[last].stop)
        assert dates[cutoff-1]==origin-2 and dates[sl].min()==first
        z,_ = v.context(day.loc[:origin-2],day.loc[first:last])
        hist = np.column_stack([x[:cutoff],z[dates[:cutoff],1:]])
        query = np.column_stack([x[sl],z[dates[sl]-first+origin-1,1:]])
        scores = {}
        for name in NAMES:
            size = x.shape[1] if name.endswith("stock") else hist.shape[1]
            if (origin,name) not in models:
                models[origin,name] = fit(hist[:,:size],y[:cutoff],dates[:cutoff],name.startswith("quadratic"))
            scores[name] = posterior(models[origin,name],query[:,:size])
        return scores
    return predict


def run():
    keys,day,x,_ = data.inputs()
    data.run_review(48,keys,build(keys,day,x),NAMES)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        run()
