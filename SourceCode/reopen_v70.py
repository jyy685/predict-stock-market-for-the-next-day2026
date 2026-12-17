"""Reopen the rejected V32 proposal without changing its scoring rule."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

import amplitude_v32 as a
import evaluate_v32 as old
import market_evaluation as ev
from pair_market_v24 import aligned
from stress_v14 import sample_dates

OUT = Path("Results/V70")
MAIN = "V21_extra"
LABELS = ["B", "BA", "legacy", "BZ", "BZA", "dv", "A"]
REF = {"BA":"B", "BZA":"BZ", MAIN:"V21"}
SEED = 20261215 + 321


def save(data, name):
    pd.DataFrame(data).to_csv(OUT / (name + ".csv"), index=False, float_format="%.12g")


def forecast(x, y, origin, begin, end):
    fit = a.fit_prefix(origin, x.loc[:origin-2, a.INPUT], y.loc[:origin-2])
    out = fit.predict(x.loc[begin:end, a.INPUT])
    out["A"] = x.loc[begin:end, "A"]
    np.testing.assert_allclose(out["shift"], np.clip(2*out.dv, -.08, .08), atol=0, rtol=0)
    return out


def evaluate(period, origin, dates, truth, base, pred):
    n = len(pred)
    idx = dates - pred.index[0]
    count = np.bincount(idx)
    pos = np.bincount(idx, weights=truth)
    pairs = np.outer(pos, count-pos)
    far = np.abs(np.subtract.outer(pred.index.to_numpy(), pred.index.to_numpy())) >= 12
    ph = np.eye(12)[np.arange(n) % 12].T
    shift = pred["shift"].to_numpy()
    update = a.apply_shift(dates, base, pred[["shift"]])
    np.testing.assert_allclose(update, base + shift[idx], atol=0, rtol=0)
    rows, wins = [], {}
    for name in LABELS + ["V21", MAIN]:
        if name in LABELS:
            score = pred[name].to_numpy()
            diff = np.subtract.outer(score, score)
            w = pairs * ((diff>0) + .5*(diff==0))
            ref = score[idx]
        else:
            ref = base if name == "V21" else update
            _, w, check, level, within = ev.block_metrics(truth, dates, ref)
            np.testing.assert_array_equal(pairs, check)
            pred[name] = level
            if name == "V21":
                oldwithin = within
            else:
                np.testing.assert_array_equal(oldwithin, within)
        wins[name] = w
        pooled = w.sum()/pairs.sum()
        np.testing.assert_allclose(pooled, roc_auc_score(truth, ref), atol=1e-12, rtol=0)
        rows.append(dict(period=period, fit_end=origin-2, model=name,
                         pooled=pooled, far=w[far].sum()/pairs[far].sum(),
                         sparse12=np.mean(ev.quadratic(ph,w)/ev.quadratic(ph,pairs)),
                         daily=np.mean(w.diagonal()/pairs.diagonal())))
    results = pd.DataFrame(rows).set_index("model")
    for name, control in REF.items():
        for k in ("pooled","sparse12","far"):
            results.loc[name,"gain_"+k] = results.loc[name,k]-results.loc[control,k]
    pred["rate"] = pos/count
    base_order, new_order, actual = [np.subtract.outer(pred[k].to_numpy(), pred[k].to_numpy())
                                     for k in ("V21",MAIN,"rate")]
    changed = np.triu(base_order*new_order<0)
    improved = changed & (new_order*actual>0)
    harmed = changed & (new_order*actual<0)
    d = wins[MAIN]-wins["V21"]
    lo = 1.-np.eye(n)
    deleted = ev.quadratic(lo,d)/ev.quadratic(lo,pairs)
    bt = ev.draws(n)[np.random.default_rng(SEED+origin).permutation(ev.DRAW_COUNT)]
    boot = ev.quadratic(bt,d)/ev.quadratic(bt,pairs)
    audit = dict(period=period,corrected=int(improved.sum()),harmed=int(harmed.sum()),
                 sign_flips=int((pred.V21*pred[MAIN]<0).sum()),min_loo=deleted.min(),max_loo=deleted.max(),
                 capped=int(np.sum(abs(shift)>=.08)),sd=shift.std(),q025=np.quantile(boot,.025),
                 q975=np.quantile(boot,.975))
    pred["period"] = period
    return results.reset_index(), pred.reset_index(), audit, boot


def train():
    x,y,keys = a.history("Train")
    folds, daily, checks, samples = [], [], [], []
    for tag,(o,b,e) in old.TRAIN.items():
        r,p,c,s = evaluate(tag,o,*old.chronology(tag,keys),forecast(x,y,o,b,e))
        folds.append(r)
        daily.append(p)
        checks.append(c)
        if tag in old.PRIMARY:
            samples.append(s)
        print("recomputed",tag,flush=True)
    daily = pd.concat(daily)
    folds = pd.concat(folds)
    for frame,filename,cols,fields in [(daily,"daily",["period","date_enc"],["B","BA","BZ","BZA","legacy","dv","shift","V21","rate"]),
            (folds,"folds",["period","model"],["pooled","daily","far","sparse12"])]:
        orig = pd.read_csv(a.ROOT/(filename+".csv")).set_index(cols)
        reproduced = frame.set_index(cols)
        shared = orig.index.intersection(reproduced.index)
        assert len(shared)==(425 if filename=="daily" else 56)
        error = (orig.loc[shared,fields]-reproduced.loc[shared,fields]).abs().to_numpy().max()
        print(filename,"max archived error",error,flush=True)
        assert error<1e-8
    print("Train paired block interval",np.quantile(np.mean(samples,axis=0),[.025,.975]))
    return x,y,keys,folds,daily,checks,samples


def stress(x,y,keys):
    pred = forecast(x,y,50,50,274)
    dates,truth,base = aligned("early",50,50,274,keys)
    rows = []
    rng = np.random.default_rng(SEED)
    _,w,pairs,_,_ = ev.block_metrics(truth,dates,base)
    adjusted = a.apply_shift(dates,base,pred[["shift"]])
    _,v,_,_,_ = ev.block_metrics(truth,dates,adjusted)
    for m,n in [(200,16),(225,18)]:
        ids,_,_ = sample_dates(rng,m,n,5000,5)
        ix = np.arange(len(ids))[:,None]
        groups = np.zeros((len(ids),len(pred)))
        groups[ix,ids]=1
        den = ev.quadratic(groups,pairs)
        orig = ev.quadratic(groups,w)/den
        new = ev.quadratic(groups,v)/den
        delta = new-orig
        for i in (0,len(ids)-1):
            use = np.isin(dates,50+ids[i])
            for z,vals in ((base,orig),(adjusted,new)):
                np.testing.assert_allclose(vals[i],roc_auc_score(truth[use],z[use]),atol=1e-12,rtol=0)
        rows.append(dict(days=n,first=50,last=49+m,fit_end=48,reps=len(delta),
                         base=orig.mean(),adjusted=new.mean(),gain=delta.mean(),win=(delta>0).mean(),
                         q05=np.quantile(delta,.05),q95=np.quantile(delta,.95)))
    save(rows,"stress")
    print(pd.DataFrame(rows).to_string(index=False))


def run():
    x,y,keys,folds,daily,checks,samples = train()
    z,_,vk = a.history("Validation")
    pred = forecast(pd.concat([x,z]),y,250,250,274)
    rows,days,audit,_ = evaluate("validation",250,*aligned("validation",250,250,274,vk),pred)
    print(rows.round(7).to_string(index=False),audit,flush=True)
    checks.append(audit)
    save(checks,"checks")
    save(pd.concat([daily,days]),"daily")
    save(pd.concat([folds,rows]),"folds")
    out = []
    for name,tags in (("main",old.PRIMARY),("shift",old.SHIFTS)):
        t = folds[folds.period.isin(tags)].groupby("model").mean(numeric_only=True).drop(columns="fit_end")
        out.append(t.reset_index().assign(period=name))
    save(pd.concat(out+[rows]),"summary")
    save([dict(period="main",q025=np.quantile(np.mean(samples,axis=0),.025),
               q975=np.quantile(np.mean(samples,axis=0),.975))],"interval")
    stress(pd.concat([x,z]),y,pd.concat([keys,vk],ignore_index=True))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
