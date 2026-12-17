"""Date-block resampling of auxiliary market forecasts. Only Train is needed."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import market_evaluation as ev
from evaluate_v30 import Block, aligned
from review_v24 import PRIMARY, SHIFTS, TRAIN

OUT = Path("Results/V44")
SEED = 20261216
MODELS = ["spread","vote"]
SETS = [("chg_iqr","turn_iqr","liq_sd","breadth"),
        ("breadth","mean5","persistence","persistence_change","signed_streak"),
        ("size_split","sector_spread","repair","closing","turn_imbalance")]
COLS = sorted(set().union(*SETS))
WINDOWS = PRIMARY + SHIFTS + ["frozen"]


def train_inputs():
    keys = pd.read_parquet("Train.parquet",columns=["sample_id","date_enc","Stk_enc","label"])
    keys = keys.sort_values(["date_enc","Stk_enc"]).reset_index(drop=True)
    assert keys.sample_id.is_unique and keys.label.isin([0,1]).all()
    x = pd.read_parquet("outputs/market_v5/daily.parquet",columns=["date_enc",*COLS],
                        filters=[("date_enc","<",250)]).sort_index()
    if "date_enc" in x:
        x = x.set_index("date_enc").sort_index()
    np.testing.assert_array_equal(x.index,np.arange(250))
    assert np.isfinite(x.values).all() and set(x.columns)==set(COLS)
    return keys,x,keys.groupby("date_enc").label.mean()


def ecdf(fit,values):
    a = np.sort(fit)
    return (np.searchsorted(a,values,"left")+np.searchsorted(a,values,"right"))/(2*len(a))


def bootstrap(n,width,seed,reps=384):
    rng = np.random.default_rng(seed)
    starts = rng.integers(n,size=(reps,(n+width-1)//width))
    index = ((starts[:,:,None]+np.arange(width))%n).reshape(reps,-1)[:,:n]
    counts = np.zeros((reps,n))
    np.add.at(counts,(np.arange(reps)[:,None],index),1)
    return counts


def forecasts(origin,fit,rate,future,width=5):
    n = origin-1
    assert len(fit)==n and 0<origin<=250 and future.index.min()>=origin
    np.testing.assert_array_equal(fit.index,np.arange(n))
    np.testing.assert_array_equal(rate.index,fit.index)
    if set(fit)!=set(COLS) or set(future)!=set(COLS):
        raise ValueError("Only the declared market covariates are permitted")
    w = bootstrap(n,width,SEED+origin+width)
    y = rate.to_numpy()
    values = pd.concat([fit,future])
    x = {c:np.sqrt(12)*(ecdf(fit[c],values[c])-.5) for c in COLS}
    predictions = []
    for cols in SETS:
        design = np.column_stack([np.ones(len(values)),*[x[c] for c in cols]])
        xt = design[:n].T[None,:,:]*w[:,None,:]
        penalty = np.diag([0]+[.5*n]*len(cols))
        beta = np.linalg.solve(xt@design[:n]+penalty,(xt@y)[...,None])[...,0]
        predictions.append(beta@design.T)
    pred = np.concatenate(predictions)
    sd = pred.std(axis=0)
    p = (pred[:,n:]>.5).mean(axis=0)
    return pd.DataFrame(dict(spread=ecdf(sd[:n],sd[n:]),vote=4*p*(1-p),
                             raw_sd=sd[n:],share=p,avg=pred[:,n:].mean(axis=0)),index=future.index)


def loss(level,rate):
    a = np.subtract.outer(level,level)
    b = np.subtract.outer(rate,rate)
    return (np.abs(b)*np.where(a==0,.5,a*b<0)).sum(axis=1)/(len(level)-1)


def changes(level,u):
    if not np.isfinite(u).all() or np.min(u)<0 or np.max(u)>1:
        raise ValueError("Bad uncertainty")
    return -.5*level*u


def diagnose(block,period,name,u):
    miss = loss(block.level,block.rate)
    k = len(u)//3
    def tail(v):
        cut = np.sort(v)[-k]
        return ((v>cut)+(v==cut)*((k-(v>cut).sum())/(v==cut).sum()))/k
    hi,lo = tail(u),tail(-u)
    wrong = (block.level>0)!=(block.rate>.5)
    return dict(period=period,model=name,low=lo@miss,high=hi@miss,
                high_minus_low=(hi-lo)@miss,
                rho=spearmanr(miss,u).statistic,low_errors=lo@wrong,
                high_errors=hi@wrong,tied=len(u)-len(np.unique(u)))


def evaluate(period,keys,x,y):
    origin,first,last = TRAIN[period]
    block = Block(*aligned(period,origin,first,last,keys))
    args = (origin,x.loc[:origin-2],y.loc[:origin-2],x.loc[first:last])
    pred = forecasts(*args)
    pred["spread10"] = forecasts(*args,width=10).spread
    np.testing.assert_allclose(block.rate,y.loc[first:last],atol=1e-12)
    pred["V21"] = block.level
    pred["rate"] = block.rate
    pred["regret"] = loss(block.level,block.rate)
    pred["period"] = period
    records,perms,diag = [],[],[]
    scenarios = {m:pred[m].to_numpy() for m in [*MODELS,"spread10"]}
    for name in MODELS:
        scenarios[name+"_uniform"] = np.full(len(pred),scenarios[name].mean())
        diag.append(diagnose(block,period,name,scenarios[name]))
    scenarios["uniform25"] = np.full(len(pred),.5)
    for name,u in scenarios.items():
        delta = changes(block.level,u)
        score = block.base + delta[block.idx]
        _,wins,pairs,level,daily = ev.block_metrics(block.y,block.date,score)
        np.testing.assert_array_equal(pairs,block.pairs)
        np.testing.assert_array_equal(daily,block.daily)
        np.testing.assert_allclose(level,block.level+delta,atol=1e-10,rtol=0)
        np.testing.assert_array_equal(level>0,block.level>0)
        row = block.compare(name,"V21",wins)
        moved = np.subtract.outer(block.level,block.level)*np.subtract.outer(level,level)<0
        row.update(period=period,train_end=origin-2,base=block.reference["pooled"],
                   shrink=u.mean()/2,changed=int(np.triu(moved,1).sum()),
                   regret_delta=(loss(level,block.rate)-pred.regret.to_numpy()).mean())
        records.append(row)
        if name in MODELS:
            pred[name+"_level"] = level
            if period in PRIMARY:
                rng = np.random.default_rng(SEED+origin)
                for r in range(24):
                    d = changes(block.level,rng.permutation(u))
                    auc = roc_auc_score(block.y,block.base+d[block.idx])
                    perms.append(dict(period=period,model=name,shuffle=r,gain=auc-row["base"]))
    _,sim = ev.paired_tests({"base":block.wins["V21"],**{m:block.wins[m] for m in scenarios}},block.pairs,origin)
    return records,perms,diag,pred.reset_index(),sim


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    keys,x,y = train_inputs()
    folds,perms,diag,daily,sims = [],[],[],[],[]
    for period in WINDOWS:
        rows,p,d,f,s = evaluate(period,keys,x,y)
        folds.extend(rows)
        perms.extend(p)
        diag.extend(d)
        daily.append(f)
        if period in PRIMARY:
            sims.append(s)
        print(period,flush=True)
    folds,perms,diag = map(pd.DataFrame,[folds,perms,diag])
    rows = []
    for model,part in folds.groupby("model",sort=False):
        by = part.set_index("period")
        roll = by.loc[PRIMARY]
        row = dict(model=model,**roll[["pooled","base","gain_pooled","gain_far","gain_sparse12","gain_four",
                                        "shrink","regret_delta"]].mean().to_dict(),
                   shift=by.loc[SHIFTS].gain_pooled.mean(),frozen=by.loc["frozen","gain_pooled"],
                   wins=int((roll.gain_pooled>0).sum()),changed=roll.changed.sum())
        row["low"],row["high"] = np.quantile(np.mean([s[model] for s in sims],axis=0),[.025,.975])
        row["passed"] = False
        if model in MODELS:
            ref = folds[(folds.model==model+"_uniform")&folds.period.isin(PRIMARY)]
            draws = perms[perms.model==model].groupby("shuffle").gain.mean()
            gap = diag[(diag.model==model)&diag.period.isin(PRIMARY)].high_minus_low.mean()
            row.update(uniform_gain=ref.gain_pooled.mean(),null_gain=draws.mean(),beats=int((draws<row["gain_pooled"]).sum()),
                       high_minus_low=gap)
            row["passed"] = (min(row[k] for k in ("gain_pooled","gain_far","gain_sparse12","gain_four","shift",
                                                 "frozen","high_minus_low"))>0 and row["wins"]>=2 and
                             row["beats"]>=20 and row["gain_pooled"]>row["uniform_gain"])
        rows.append(row)
    summary = pd.DataFrame(rows)
    for name,frame in dict(summary=summary,folds=folds,permutations=perms,diagnostics=diag,
                           daily=pd.concat(daily)).items():
        frame.to_csv(OUT/(name+".csv"),index=False,float_format="%.12g",lineterminator="\n")
    print(summary.round(7).to_string(index=False),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
