"""One frozen candidate, trained strictly on Train. Compare against archived V21."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import shared_v47 as data
from shared_v47 import v
import reaction_v47 as cell
import pair_market_v24 as pm
from explore_v54 import crossed, B, f


def fit(train,origin):
    keys,day,x,z = train
    n = origin-1
    if not 0<n<=len(day) or origin>250:
        raise ValueError("Bad training cutoff")
    fit_day = day.iloc[:n]
    xx,xy = np.zeros((720,7,7)),np.zeros((720,7))
    counts = []
    y = keys.label.to_numpy(float)
    for sl in data.blocks(keys)[:n]:
        code = v.encode(z[sl,:10])
        counts.append(v.cell_counts(code,y[sl]))
        a,b = cell.centered(code,x[sl,-7:].astype(float),y[sl])
        xx += a
        xy += b
    beta = np.linalg.solve(xx+.5*n*np.eye(7),xy[...,None])[...,0]
    w,rate = map(np.stack,zip(*counts))
    def predict(ids,future,features,state):
        if future.index.min()<origin or "label" in ids:
            raise ValueError("Expect unseen dates and no labels")
        np.testing.assert_array_equal(ids.date_enc.unique(),future.index)
        design,_ = v.context(fit_day,future)
        delta = -.025*design[:,2]
        table = cell.estimate(w,rate-delta[:n,None],design,n)+delta[n:,None]
        return np.concatenate([cell.adjusted(table[i],beta,v.encode(state[sl,:10]),features[sl,-7:].astype(float))
                               for i,sl in enumerate(data.blocks(ids))])
    return predict


def run():
    selected = pd.read_csv(B/"summary.csv")
    assert selected.loc[selected.screen,"model"].tolist()==["dist21_mixrank"]
    train = data.inputs()
    keys,day,x,z = train
    mask = keys.date_enc.between(100,149).to_numpy()
    check = fit(train,100)(keys.loc[mask,v.KEYS],day.loc[100:149],x[mask],z[mask])
    with np.load("outputs/v52/cells/pred_100_100.npz") as cache:
        err = np.max(abs(check-cache["dispersion"]))
        print("reproduction",err,flush=True)
        assert err<1e-12
    predict = fit(train,250)
    raw,d,x,z = data.inputs("Validation")
    alt = predict(raw[v.KEYS],d,x,z)
    b = f.Block(*pm.aligned("validation",250,250,274,raw))
    mix = crossed(b.base,alt,b.bounds)["dist21_mixrank"]
    _,w,den,_,daily = f.ev.block_metrics(b.y,b.date,mix)
    np.testing.assert_array_equal(den,b.pairs)
    ref = b.wins["V21"]
    row = b.compare("dist21_mixrank","V21",w)
    _,s = f.ev.paired_tests({"base":ref,"mix":w},den,250)
    row["low"],row["high"] = np.quantile(s["mix"],[.025,.975])
    row.update(days_won=int((daily>b.daily).sum()),fit_end=248,max_error=err)
    row["pass_direction"] = min(row[k] for k in ["gain_daily","gain_sparse12","gain_pooled","gain_far"])>=0
    f.save([b.compare("V21","V21",ref),row],B/"validation.csv")
    f.save(dict(date_enc=b.days,V21=b.daily,mix=daily,gain=daily-b.daily),B/"validation_days.csv")
    print(row)
    if row["pass_direction"]:
        placebo(b,alt)


def placebo(b,alt):
    # Preserve the V21 rank band but break fine-grained stock associations.
    rng = np.random.default_rng(551216)
    rows = []
    bands = [np.array_split(np.argsort(b.base[l:r])+l,10) for l,r in zip(b.bounds,b.bounds[1:])]
    for rep in range(99):
        a = alt.copy()
        for group in bands:
            for ix in group:
                a[ix] = rng.permutation(alt[ix])
        mix = crossed(b.base,a,b.bounds)["dist21_mixrank"]
        w = f.ev.compare_matrix(b.y,mix,b.bounds)
        rows.append(dict(rep=rep,**b.measure(w)))
    f.save(rows,B/"placebo.csv")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
