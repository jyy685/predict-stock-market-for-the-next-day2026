"""V54 historical-anchor ranking. V55 swap daily distributions and stock ranks."""
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import formula_v50 as f

A,B = Path("Results/V54"),Path("Results/V55")
FIELDS = ["D","P","breadth","T","repair","sector_spread","network_pressure","chg_skew"]
SEED = 541216


def design(history,q):
    z = f.atoms(history,q)
    return np.column_stack([z[k] for k in FIELDS])


def pair_features(a,b):
    return np.concatenate([a-b,(a+b)/2,abs(a-b)],axis=-1)


def tendency(predict,q,x):
    # Antisymmetrization enforces P(a>b)+P(b>a)=1, including self comparisons.
    a,b = np.broadcast_arrays(q[:,None,:],x[None,:,:])
    def proba(a,b):
        features = pair_features(a,b)
        return predict(features.reshape(-1,features.shape[-1]))[:,1].reshape(a.shape[:2])
    return .5+.5*(proba(a,b)-proba(b,a))


def build(history,y):
    x = design(history,history)
    assert len(x)==len(y) and np.isfinite(y).all()
    i,j = np.where(abs(np.subtract.outer(history.index.to_numpy(),history.index.to_numpy()))>=12)
    target = y[i]>y[j]
    weight = abs(y[i]-y[j])
    weight /= weight.mean()
    tree = ExtraTreesClassifier(n_estimators=128,max_depth=4,min_samples_leaf=32,
                                random_state=SEED,n_jobs=1)
    tree.fit(pair_features(x[i],x[j]),target,sample_weight=weight)
    linear = LogisticRegression(fit_intercept=False,C=1/len(i),max_iter=300)
    linear.fit(x[i]-x[j],target,sample_weight=weight)
    direct = ExtraTreesRegressor(n_estimators=128,max_depth=4,min_samples_leaf=6,
                                 random_state=SEED,n_jobs=1).fit(x,y)

    def score(q):
        p = tendency(tree.predict_proba,q,x).mean(1)
        diff = (q[:,None,:]-x[None,:,:]).reshape(-1,x.shape[1])
        l = linear.predict_proba(diff)[:,1].reshape(len(q),len(x)).mean(1)
        return np.column_stack([p,l,direct.predict(q)])
    reference = score(x)
    mean,sd = reference.mean(0),reference.std(0)
    if min(sd)<1e-8:
        raise ValueError("Degenerate fit")
    def forecast(q):
        return ((score(design(history,q))-mean)/sd).clip(-3,3)
    return forecast


def transfer(order,distribution):
    if len(order)!=len(distribution):
        raise ValueError("Different stock counts")
    return np.interp(rankdata(order)-1,np.arange(len(order)),np.sort(distribution))


def crossed(orig,alt,bounds):
    if bounds[0]!=0 or bounds[-1]!=len(orig) or len(orig)!=len(alt):
        raise ValueError("Invalid boundaries")
    parts = []
    for left,right in zip(bounds,bounds[1:]):
        a,b = orig[left:right],alt[left:right]
        parts.append(np.column_stack([transfer(a,b),transfer(b,a),transfer(rankdata(a)+rankdata(b),a)]))
    return dict(zip(["dist52_rank21","dist21_rank52","dist21_mixrank"],np.concatenate(parts).T,strict=True))


def summarize(rows,draws,path):
    folds = pd.DataFrame(rows)
    f.save(folds,path/"folds.csv")
    metrics = ["pooled","sparse12","daily","gain_pooled","gain_sparse12","gain_daily","gain_far","gain_four"]
    summary = []
    for name,g in folds.groupby("model",sort=False):
        all_rows = g.set_index("period")
        m = all_rows.loc[f.PRIMARY]
        r = m[metrics].mean().to_dict()
        r.update(model=name,wins=(m.gain_pooled>0).sum(),shift=all_rows.loc[f.SHIFTS].gain_pooled.mean(),
                 frozen=all_rows.loc["frozen","gain_pooled"])
        r["low"],r["high"] = np.quantile(np.mean([d[name] for d in draws],axis=0),[.025,.975])
        r["screen"] = (r["wins"]>=2 and min(r[k] for k in ["gain_pooled","gain_sparse12","gain_far","gain_four"])>0
                       and min(r["shift"],r["frozen"])>=0)
        summary.append(r)
    f.save(summary,path/"summary.csv")
    print(path,pd.DataFrame(summary).round(6).to_string(index=False),flush=True)


def evaluate(keys,x,y):
    @lru_cache(maxsize=None)
    def model(origin):
        return build(x.iloc[:origin-1],y[:origin-1])

    days,errors,independent = [],[],[]
    rows = {A:[],B:[]}
    draws = {A:[],B:[]}
    for period in f.WINDOWS:
        origin,a,b = f.TRAIN[period]
        block = f.Block(*f.aligned(period,origin,a,b,keys))
        z = model(origin)(x.loc[a:b])
        scores = dict(zip(["anchor","linear","direct"],z.T,strict=True))
        baseline = f.atoms(x.iloc[:origin-1],x.loc[a:b])
        base = baseline["D"]+.25*baseline["P"]
        days.append(pd.DataFrame(dict(period=period,date_enc=block.days,fit_end=origin-2,
                             actual=block.rate,B=base,**scores)))
        for k,s in {"B":base,**scores}.items():
            independent.append(dict(period=period,model=k,**block.measure(f.market_wins(s,block.pairs))))
        with np.load(f"outputs/v52/cells/pred_{origin}_{a}.npz") as pred:
            alt = pred["dispersion"].astype(float)
        with np.load(f"outputs/v52/cells/{period}.npz") as cache:
            np.testing.assert_array_equal(block.date,cache["date"])
            np.testing.assert_array_equal(block.pairs,cache["pairs"])
            np.testing.assert_array_equal(f.ev.compare_matrix(block.y,alt,block.bounds),cache["dispersion"])
        swap = crossed(block.base,alt,block.bounds)
        for path,versions in [(A,{k:block.base+.1*s[block.idx] for k,s in scores.items()}),
                              (B,dict(V21=block.base,V52_D=alt,**swap))]:
            ref = block.wins["V21"]
            mats = {"base":ref}
            for name,pred in versions.items():
                _,w,pairs,_,_ = f.ev.block_metrics(block.y,block.date,pred)
                np.testing.assert_array_equal(block.pairs,pairs)
                if path==A:
                    np.testing.assert_array_equal(w.diagonal(),ref.diagonal())
                mats[name] = w
                rows[path].append(dict(period=period,train_end=origin-2,**block.compare(name,"V21",w)))
                if period in f.PRIMARY:
                    diff = w-ref
                    wrong = (np.subtract.outer(block.level,block.level)*np.subtract.outer(block.rate,block.rate))<0
                    same = np.eye(len(w),dtype=bool)
                    parts = {"wrong":wrong,"other_cross":~(wrong|same),"same":same}
                    gains = {k:diff[mask].sum()/pairs.sum() for k,mask in parts.items()}
                    np.testing.assert_allclose(sum(gains.values()),diff.sum()/pairs.sum(),atol=1e-12)
                    errors.append(dict(period=period,model=name,**gains))
            if period in f.PRIMARY:
                draws[path].append(f.ev.paired_tests(mats,block.pairs,origin)[1])
        print(period,flush=True)
    for path in [A,B]:
        summarize(rows[path],draws[path],path)
    f.save(pd.concat(days),A/"daily.csv")
    f.save(independent,A/"market.csv")
    f.save(errors,B/"sources.csv")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        keys,x,y,n = f.inputs()
        evaluate(keys,x,y)
