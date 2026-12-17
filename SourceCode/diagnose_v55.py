"""Post-hoc attribution, using realized day rates ONLY for evaluation."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.metrics import roc_auc_score
from validate_v55 import f, data, v, fit, B, pm, crossed


def table(block):
    # Pure day-score model. 'oracle' is an unobservable hindsight diagnostic.
    oracle = f.market_wins(block.rate,block.pairs)
    market = f.market_wins(block.level,block.pairs)
    ix = np.arange(len(block.days)-24)[:,None]+np.arange(25)
    groups = np.zeros((len(ix),len(block.days)))
    np.put_along_axis(groups,ix,1.,axis=1)
    den = f.ev.quadratic(groups,block.pairs)
    def auc(w):
        return f.ev.quadratic(groups,w)/den
    frame = pd.DataFrame(dict(first=block.days[ix[:,0]],last=block.days[ix[:,-1]],
                              rate_sd=block.rate[ix].std(1),oracle=auc(oracle),
                              market=auc(market),full=auc(block.wins["V21"]),
                              daily=block.daily[ix].mean(1)))
    frame["opportunity"] = frame.oracle-.5
    frame["capture"] = (frame.market-.5)/frame.opportunity
    frame["stock_effect"] = frame.full-frame.market
    assert (frame.capture.abs()<=1+1e-10).all()
    if len(block.days)==25:
        for k,s in [("market",block.level),("oracle",block.rate)]:
            np.testing.assert_allclose(frame.at[0,k],roc_auc_score(block.y,s[block.idx]),atol=1e-12,rtol=0)
    return frame


def run():
    train = data.inputs()
    snapshots,dates = [],[]
    for period in [*f.PRIMARY,"validation"]:
        if period=="validation":
            raw,d,x,z = data.inputs("Validation")
            alt = fit(train,250)(raw[v.KEYS],d,x,z)
            args = pm.aligned(period,250,250,274,raw)
        else:
            origin,a,b = f.TRAIN[period]
            with np.load(f"outputs/v52/cells/pred_{origin}_{a}.npz") as p:
                alt = p["dispersion"]
            args = f.aligned(period,origin,a,b,train[0])
        block = f.Block(*args)
        snapshots.append(table(block).assign(period=period))
        mix = crossed(block.base,alt,block.bounds)["dist21_mixrank"]
        def day_auc(pred):
            return f.ev.compare_matrix(block.y,pred,block.bounds).diagonal()/block.pairs.diagonal()
        # Each group below uses the outcome and must stay in retrospective diagnostics.
        dates.append(pd.DataFrame(dict(period=period,date_enc=block.days,
                   actual=block.rate,extreme=abs(block.rate-.5)>=.3,
                   V21=block.daily,V52=day_auc(alt),mix=day_auc(mix))))
    all_rows = pd.concat(snapshots,ignore_index=True)
    f.save(all_rows,B/"rolling25.csv")
    fixed = all_rows[all_rows["first"]%25==0].copy()
    f.save(fixed,B/"segments25.csv")
    print(fixed.round(6).to_string(index=False))
    h = fixed.iloc[:-1]
    q = fixed.iloc[-1]
    # Exact midpoint decomposition per matched pair, then average the six comparisons.
    a = ((q.opportunity-h.opportunity)*(q.capture+h.capture)*.5).mean()
    b = ((q.capture-h.capture)*(q.opportunity+h.opportunity)*.5).mean()
    c = q.stock_effect-h.stock_effect.mean()
    np.testing.assert_allclose(a+b+c,q.full-h.full.mean(),atol=1e-12)
    delta = dict(historical=h.full.mean(),validation=q.full,gap=q.full-h.full.mean(),
                 opportunity=a,capture=b,stock_effect=c)
    print(delta)
    f.save([delta],B/"attribution.csv")
    all_days = pd.concat(dates,ignore_index=True)
    all_days["gain"] = all_days.mix-all_days.V21
    np.testing.assert_allclose(all_days.tail(25).gain,pd.read_csv(B/"validation_days.csv").gain,atol=1e-10)
    f.save(all_days,B/"diagnostic_days.csv")
    all_days["split"] = np.where(all_days.period=="validation","validation","rolling")
    groups = all_days.groupby(["split","extreme"]).agg(days=("date_enc","size"),V21=("V21","mean"),
        V52=("V52","mean"),mix=("mix","mean"),gain=("gain","mean")).reset_index()
    print(groups.round(6).to_string(index=False))
    f.save(groups,B/"extremes.csv")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
