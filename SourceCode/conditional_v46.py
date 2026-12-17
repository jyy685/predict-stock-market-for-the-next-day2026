"""Direction-specific empirical probability tables, trained without V21 scores."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
import cells_v45 as cells
from overnight_v37 import B,Z

OUT = Path("Results/V46")
CACHE = Path("outputs/v46")
NAMES = ["source","trend","sign"]


def encode(x):
    q = (rankdata(x,axis=0)-.5)/len(x)
    i,j = np.where(~np.eye(10,dtype=bool))
    return np.floor(5*q[:,i]).astype(np.uint8)*2+(q[:,j]>=.5)


def indices(code,flag):
    return code+10*flag[:,None]+20*np.arange(90)


def counts(code,flag,y):
    ok = flag>=0
    ix = indices(code[ok],flag[ok]).ravel()
    n = np.bincount(ix,minlength=1800)
    hits = np.bincount(ix,weights=np.repeat(y[ok],90),minlength=1800)
    return np.minimum(n/30.,1.),hits/n.clip(1)


def lookup(table,code,flag):
    ok = flag>=0
    pred = table[indices(code,flag.clip(0))].mean(axis=1)
    if (~ok).any():
        other = table[indices(code[~ok],np.ones((~ok).sum(),int))].mean(axis=1)
        pred[~ok] = (pred[~ok]+other)*.5
    return pred


def source(frame,n):
    x = frame[[*B,*Z,"A","T"]].to_numpy()
    x = (x-x[:n].mean(axis=0))/x[:n].std(axis=0).clip(1e-8)
    z = np.column_stack([np.ones(len(x)),x])
    y = frame.R.to_numpy()
    residual = y-z@np.linalg.lstsq(z[:n],y[:n],rcond=1e-10)[0]
    return (residual/residual[:n].std().clip(1e-8)).clip(-3,3)


def fit(origin,first,last,day,frame,w,rate):
    n = origin-1
    assert 0<n<=len(w) and origin<=first and last<=249
    future = day.loc[first:last]
    hist = day.iloc[:n]
    x,_ = cells.context(hist,future)
    idx = np.r_[np.arange(n),np.arange(first,last+1)]
    persistence = np.tanh(np.maximum(day.persistence.to_numpy()[idx],0)/.05)
    share = source(frame.loc[idx],n)
    direction = np.tile(np.repeat([-1.,1.],10),90)
    tables = {}
    for name in NAMES:
        mat = np.column_stack([x,persistence,share])[:,:{"source":7,"trend":6,"sign":5}[name]]
        prior = np.zeros((1800,mat.shape[1]))
        prior[:,:3] = [.45,.10,.025]
        if name!="sign":
            prior[:,5] = .02*direction
        penalty = np.eye(mat.shape[1])*n
        penalty[0,0] *= .05
        xt = mat[:n].T[None,:,:]*w[:n].T[:,None,:]
        gram = xt@mat[:n]+penalty
        rhs = (mat[:n].T@(w[:n]*rate[:n])).T+prior@penalty
        coefs = np.linalg.solve(gram,rhs[...,None])[...,0]
        tables[name] = (mat[n:]@coefs.T).clip(.001,.999)
    return tables


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    keys,day,code = cells.inputs(encode,90)
    data = pd.read_parquet("Train.parquet",columns=cells.KEYS+["up_lag0"])
    data = data.sort_values(["date_enc","Stk_enc"]).reset_index(drop=True)
    for c in cells.KEYS:
        np.testing.assert_array_equal(data[c],keys[c])
    frame = pd.read_csv("Results/V37/features.csv").set_index("date_enc")
    np.testing.assert_array_equal(frame.index,day.index)
    flag = data.up_lag0.to_numpy(int)
    assert np.isin(flag,[-1,0,1]).all()
    y = keys.label.to_numpy(float)
    ids = keys.groupby("date_enc",sort=True).indices
    w,rate = map(np.stack,zip(*[counts(code[ix],flag[ix],y[ix]) for d,ix in ids.items() if d<=198]))
    def predict(origin,first,last):
        table = fit(origin,first,last,day,frame,w,rate)
        return {m:np.concatenate([lookup(table[m][i],code[ids[t]],flag[ids[t]])
                for i,t in enumerate(range(first,last+1))]) for m in NAMES}
    cells.evaluate_windows(keys,predict,NAMES,OUT,CACHE)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
