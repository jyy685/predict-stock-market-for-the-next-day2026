"""Single-stage conditional estimation using joint stock-state cells."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri, softmax
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

import market_evaluation as ev
from evaluate_v30 import Block, aligned
from review_v24 import PRIMARY, SHIFTS, TRAIN
from uncertainty_v44 import ecdf, WINDOWS

OUT = Path("Results/V45")
CACHE = Path("outputs/v45")
STATE = ["v_change_rank","v_gap_rank","v_intra_rank","v_location","v_turn",
         "v_size","v_range_rank","v_lagmean","tick_rank","v_liq_rank"]
CONTEXT = ["base_chg_iqr","base_turn_iqr","base_liq_sd","breadth_decay",
           "breadth","persistence","sector_spread"]
KEYS = ["sample_id","date_enc","Stk_enc"]
NAMES = ["kernel","local","flat","zero_prior"]


def inputs(encoder=None,columns=45):
    keys = pd.read_parquet("Train.parquet",columns=KEYS+["label"]).sort_values(
        ["date_enc","Stk_enc"]).reset_index(drop=True)
    assert keys.sample_id.is_unique and keys.label.isin([0,1]).all()
    frame = keys[KEYS].copy()
    for path,cols in [("outputs/v14/Train_features.parquet",[s for s in STATE if s!="tick_rank"]),
                      ("outputs/v19/Train_node.parquet",["tick_rank"])]:
        features = pd.read_parquet(path,columns=KEYS+cols)
        for col in KEYS:
            np.testing.assert_array_equal(features[col],keys[col])
        frame[cols] = features[cols].to_numpy()
    assert np.isfinite(frame[STATE]).all().all()
    day = pd.read_parquet("outputs/market_v5/daily.parquet",columns=["date_enc"]+CONTEXT,
                          filters=[("date_enc","<",250)]).sort_index()
    if "date_enc" in day:
        day = day.set_index("date_enc").sort_index()
    np.testing.assert_array_equal(day.index,np.arange(250))
    groups = frame.groupby("date_enc",sort=True).indices
    codes = np.empty((len(frame),columns),dtype=np.uint8)
    for idx in groups.values():
        codes[idx] = (encoder or encode)(frame.iloc[idx][STATE].to_numpy())
    return keys,day,codes


def encode(a):
    assert a.shape[1]==10 and np.isfinite(a).all()
    q = ((rankdata(a,axis=0)-.5)*4/len(a)).astype(np.uint8)
    i,j = np.array(list(combinations(range(10),2))).T
    return q[:,i]*4+q[:,j]


def cell_counts(codes,y):
    assert len(codes)==len(y) and np.isin(y,[0,1]).all() and np.max(codes)<16
    labels = (codes+16*np.arange(45,dtype=int)).ravel()
    n = np.bincount(labels,minlength=720)
    hits = np.bincount(labels,weights=np.repeat(y,45),minlength=720)
    return np.minimum(n/30.,1.),hits/n.clip(1)


def context(fit,dates):
    assert set(fit)==set(dates)==set(CONTEXT) and fit.index.max()<=dates.index.min()-2
    v = pd.concat([fit,dates])
    def z(c):
        return ndtri(np.clip(ecdf(fit[c],v[c]),.001349898,.998650102)).clip(-3,3)
    scale = np.mean([z(c) for c in CONTEXT[:3]],axis=0)
    persist = v.persistence.to_numpy()
    path = np.tanh(np.maximum(persist,0)/.05)*z("breadth_decay")
    linear = np.column_stack([np.ones(len(v)),scale,path,z("breadth"),z("sector_spread")])
    distance = np.column_stack([scale/.7,v.breadth.to_numpy()/.25,persist/.08])
    return linear,distance


def estimate(w,rate,fit,future):
    n = len(fit)
    assert w.shape==rate.shape==(n,720) and fit.index.max()<249
    design,dist = context(fit,future)
    x = design[:n]
    test = design[n:]
    # Each cell has its own regularized normal equations based on direct binary labels.
    penalty = np.diag([.05,1,1,1,1])*n
    xt = x.T[None,:,:]*w.T[:,None,:]
    gram = xt@x+penalty
    rhs = x.T@(w*rate)
    out = {}
    for k,prior in (("local",[.45,.1,.025,0,0]),("zero_prior",[.45,0,0,0,0])):
        beta = np.linalg.solve(gram,(rhs.T+penalty@prior)[...,None])[...,0]
        out[k] = (test@beta.T).clip(.001,.999)
    d2 = np.square(dist[n:,None,:]-dist[None,:n,:]).sum(axis=2)
    for k,weight in (("kernel",softmax(-.5*d2,axis=1)),("flat",np.ones_like(d2)/n)):
        den = weight@w
        out[k] = np.divide(weight@(w*rate),den,out=np.full_like(den,.45),where=den>0).clip(.001,.999)
    return out


def lookup(table,codes):
    return table[codes+16*np.arange(45)].mean(axis=1)


def fit_window(origin,future,context_data,weights,means):
    n = origin-1
    fit = context_data.loc[:origin-2]
    np.testing.assert_array_equal(fit.index,np.arange(n))
    if not (future.index.min()>=origin and origin<=250):
        raise ValueError("Historical cutoff violation")
    return estimate(weights[:n],means[:n],fit,future)


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    keys,day,codes = inputs()
    ids = keys.groupby("date_enc",sort=True).indices
    y = keys.label.to_numpy(float)
    counts = [cell_counts(codes[ids[t]],y[ids[t]]) for t in range(199)]
    w,rate = map(np.stack,zip(*counts))
    def predict(origin,first,last):
        pred = fit_window(origin,day.loc[first:last],day,w,rate)
        return {name:np.concatenate([lookup(pred[name][i],codes[ids[t]])
                      for i,t in enumerate(range(first,last+1))]) for name in NAMES}
    evaluate_windows(keys,predict,NAMES,OUT,CACHE)


def evaluate_windows(keys,predict,names,out,cache):
    folds,draws = [],[]
    for period in WINDOWS:
        origin,first,last = TRAIN[period]
        pred = predict(origin,first,last)
        # Only evaluation has access to V21 scores.
        b = Block(*aligned(period,origin,first,last,keys))
        for name in names:
            score = pred[name]
            assert len(score)==len(b.base) and np.all((score>=0)&(score<=1))
            _,wins,pairs,_,_ = ev.block_metrics(b.y,b.date,score)
            np.testing.assert_array_equal(b.pairs,pairs)
            row = b.compare(name,"V21",wins)
            row.update(period=period,train_end=origin-2)
            if b.four is not None:
                diff = ev.quadratic(b.four,wins-b.wins["V21"])/b.four_den
                row["wins005"] = np.mean(diff>=.005)
            folds.append(row)
        _,sim = ev.paired_tests({"base":b.wins["V21"],**{k:b.wins[k] for k in names}},b.pairs,origin)
        if period in PRIMARY:
            draws.append(sim)
        np.savez(cache/(period+".npz"),date=b.date,**{k:b.wins[k] for k in names},pairs=b.pairs)
        print(period,flush=True)
    folds = pd.DataFrame(folds)
    rows = []
    for k,g in folds.groupby("model",sort=False):
        by = g.set_index("period")
        m = by.loc[PRIMARY]
        metrics = ["pooled","sparse12","daily","gain_pooled","gain_sparse12","gain_daily",
                   "gain_far","gain_four","wins005"]
        result = m[metrics].mean().to_dict()
        result.update(model=k,wins=(m.gain_pooled>0).sum(),shift=by.loc[SHIFTS].gain_pooled.mean(),
                      frozen=by.loc["frozen","gain_pooled"])
        result["low"],result["high"] = np.quantile(np.mean([d[k] for d in draws],axis=0),[.025,.975])
        result["eligible"] = (k in names[:2] and result["wins"]>=2 and
                              min(result[a] for a in ["gain_pooled","gain_sparse12","gain_far","gain_four"])>0 and
                              min(result["shift"],result["frozen"])>=0)
        result["alternative"] = (k in names[:2] and min(result["gain_pooled"],result["gain_sparse12"])>=-.002
                                  and result["daily"]>.52 and result["wins005"]>=.25)
        rows.append(result)
    summary = pd.DataFrame(rows)
    for name,df in [("folds",folds),("summary",summary)]:
        df.to_csv(out/(name+".csv"),index=False,float_format="%.12g",lineterminator="\n")
    print(summary.round(7).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
