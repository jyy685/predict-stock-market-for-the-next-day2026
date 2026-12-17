"""Two V47 alternatives. No old scores enter training."""
from itertools import combinations
import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

import shared_v47 as data
from shared_v47 import v

NAMES = ["expanded","within","original","shuffled"]
PAIR = np.array(list(combinations(range(17),2))).T
BASE = np.flatnonzero(PAIR[1]<10)


def partition(raw,t):
    q = ((rankdata(raw,axis=0)-.5)*4/len(raw)).astype(np.uint8)
    a,b = PAIR
    codes = 4*q[:,a]+q[:,b]
    q[:,10:] = q[np.random.default_rng(data.SEED+t).permutation(len(q)),10:]
    return codes,4*q[:,a]+q[:,b]


def group_id(code):
    return code+16*np.arange(code.shape[1])


def counts(code,y):
    labels = group_id(code).ravel()
    n = np.bincount(labels,minlength=16*code.shape[1])
    hits = np.bincount(labels,weights=np.repeat(y,code.shape[1]),minlength=len(n))
    return np.minimum(n/30.,1.),hits/n.clip(1)


def centered(code,x,y=None):
    # Sum by cell, center on this snapshot only. This makes the normal
    # equations for within-cell slopes and group-level effects orthogonal.
    size = len(x)
    indices = group_id(code)
    g = csr_matrix((np.ones(indices.size),(indices.ravel(),np.repeat(np.arange(size),code.shape[1]))),
                   shape=(code.shape[1]*16,size))
    n = np.diff(g.indptr)
    sx = g@x
    mean = sx/n.clip(1)[:,None]
    if y is None:
        return indices,mean
    second = (g@(x[:,:,None]*x[:,None,:]).reshape(size,-1)).reshape(len(n),7,7)
    xy = g@(x*y[:,None])-mean*(g@y)[:,None]
    xx = second-sx[:,:,None]*mean[:,None,:]
    return xx/n.clip(30)[:,None,None],xy/n.clip(30)[:,None]


def adjusted(table,beta,code,x):
    labels,mean = centered(code,x)
    out = np.zeros(len(x))
    for j in labels.T:
        out += (table[j]+((x-mean[j])*beta[j]).sum(axis=1)).clip(.001,.999)
    return out/code.shape[1]


def estimate(w,r,design,n):
    x = design[:n]
    xt = x.T[None,:,:]*w.T[:,None,:]
    penalty = np.diag([.05,1.,1.,1.,1.])*n
    b = np.linalg.solve(xt@x+penalty,((x.T@(w*r)).T+penalty@[.45,.1,.025,0,0])[...,None])[...,0]
    return design[n:]@b.T


def build(keys,day,x,z,origins):
    cuts = {k-1 for k in origins}
    y = keys.label.to_numpy(float)
    ranges = data.blocks(keys)
    states = {}
    xx,xy = np.zeros((720,7,7)),np.zeros((720,7))
    hist = []
    for t,sl in enumerate(ranges[:max(cuts)]):
        code,null = partition(z[sl],t)
        pair = [counts(c,y[sl]) for c in [code,null]]
        hist.append(np.stack(pair))
        a,b = centered(code[:,BASE],x[sl,-7:].astype(float),y[sl])
        xx += a
        xy += b
        if t+1 in cuts:
            states[t+2] = np.linalg.solve(xx+(t+1)*.5*np.eye(7),xy[...,None])[...,0]
    h = np.stack(hist)
    def predict(origin,first,last):
        n = origin-1
        assert origin<=first and len(h)>=n and origin in states
        design,_ = v.context(day.loc[:origin-2],day.loc[first:last])
        tab,fake = [estimate(h[:n,k,0],h[:n,k,1],design,n) for k in [0,1]]
        scores = {k:[] for k in NAMES}
        for i,t in enumerate(range(first,last+1)):
            sl = ranges[t]
            code,null = partition(z[sl],t)
            for name,a,c in [("expanded",tab[i],code),("shuffled",fake[i],null)]:
                scores[name].append(a[group_id(c)].clip(.001,.999).mean(axis=1))
            raw = tab[i].reshape(-1,16)[BASE].ravel()
            scores["original"].append(v.lookup(raw.clip(.001,.999),code[:,BASE]))
            scores["within"].append(adjusted(raw,states[origin],code[:,BASE],x[sl,-7:].astype(float)))
        return {k:np.concatenate(a) for k,a in scores.items()}
    return predict


def run():
    keys,day,x,z = data.inputs()
    fn = build(keys,day,x,z,[v.TRAIN[k][0] for k in v.WINDOWS])
    result = data.run_review(47,keys,fn,NAMES)
    ref = result[result.model=="original"]
    assert np.max(np.abs(ref[["vs45_pooled","vs45_daily","vs45_sparse12"]].to_numpy()))<1e-9


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
