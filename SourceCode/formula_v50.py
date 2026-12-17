"""V50: chronological formula discovery, with a block-shuffled search audit."""
from pathlib import Path
from itertools import combinations
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from uncertainty_v44 import ecdf, WINDOWS
from review_v24 import TRAIN, PRIMARY, SHIFTS
from evaluate_v30 import Block, market_wins, aligned
import market_evaluation as ev

OUT = Path("Results/V50")
ATOM = ["base_chg_iqr","base_turn_iqr","base_liq_sd","breadth_decay","breadth","mean5",
        "pulse","persistence","persistence_change","signed_streak","dispersion5",
        "sector_spread","size_split","up_concentration","body","fade","repair","closing",
        "turn_imbalance","tail_asymmetry","flow_tail","liquidity_iqr","network_gap",
        "network_pressure","network_follow","chg_skew","turn_skew","hl_sd","open_iqr"]
EXTRA = ["A","T","R","flat_share"]
ALL = ATOM+EXTRA
SEED = 501216


def save(rows,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(path,index=False,float_format="%.12g",lineterminator="\n")


def inputs():
    keys = pd.read_parquet("Train.parquet",columns=["date_enc","Stk_enc","sample_id","label"])
    keys = keys.sort_values(["date_enc","Stk_enc"]).reset_index(drop=True)
    assert keys.sample_id.is_unique and keys.label.isin([0,1]).all()
    df = pd.read_parquet("outputs/market_v5/daily.parquet",columns=["date_enc"]+ATOM,
                         filters=[("date_enc","<",250)]).sort_index()
    if "date_enc" in df:
        df = df.set_index("date_enc").sort_index()
    aux = pd.read_csv("Results/V37/features.csv").set_index("date_enc")
    frame = df[ATOM].join(aux[EXTRA],validate="1:1")
    agg = keys.groupby("date_enc").label.agg(["mean","size"])
    np.testing.assert_array_equal(frame.index,agg.index)
    np.testing.assert_array_equal(frame.index,np.arange(250))
    assert np.isfinite(frame.to_numpy()).all()
    return keys,frame,agg["mean"].to_numpy(),agg["size"].to_numpy(float)


def atoms(fit,query):
    if set(fit)!=set(ALL) or set(query)!=set(ALL) or not np.array_equal(fit.index,np.arange(len(fit))):
        raise ValueError("Expected visible columns and a complete training prefix")
    z = {k:ndtri(np.clip(ecdf(fit[k],query[k]),.001349898,.998650102)).clip(-3,3) for k in ALL}
    z["D"] = np.mean([z[c] for c in ATOM[:3]],axis=0)
    z["P"] = np.tanh(np.maximum(query.persistence.to_numpy(),0)/.05)*z["breadth_decay"]
    return z


def library(z):
    base = z["D"]+.25*z["P"]
    signals,labels = [],[]
    def add(label,a):
        labels.extend([label,"-"+label])
        signals.extend([a,-a])
    for name,a in z.items():
        add(name,a)
    for i,j in combinations(z,2):
        add(f"({i}+{j})/2",(z[i]+z[j])*.5)
        add(f"({i}-{j})/2",(z[i]-z[j])*.5)
        add(f"({i}*{j})",z[i].clip(-2,2)*z[j].clip(-2,2))
    a = np.array(signals)
    return labels,np.vstack([base,a,base+.2*a])


def weighted_ranks(s,n):
    # Positive-weighted rank sum. Stocks share the same score within each day.
    diff = s[:,:,None]-s[:,None,:]
    return (np.sign(diff)*n[None,None,:]).sum(axis=2)*.5


def auc_from_ranks(ranks,rate,n):
    positive = np.atleast_2d(rate)*n
    mass = positive.sum(axis=1)
    return .5+(positive@ranks.T)/(mass*(n.sum()-mass))[:,None]


def diverse(best,signals):
    keep = []
    z = rankdata(signals,axis=1)
    z -= z.mean(axis=1,keepdims=True)
    norm = np.linalg.norm(z,axis=1)
    z /= norm[:,None].clip(1e-10)
    for index in best:
        if norm[index]>0 and (not keep or np.max(np.abs(z[keep]@z[index]))<=.85):
            keep.append(int(index))
        if len(keep)==5:
            return keep
    raise ValueError("Insufficient distinct expressions")


class Search:
    def __init__(self,frame,y,n):
        self.x,self.y,self.n = frame,y,n
        self.audit,self.picks,self.screen,self.nulls = [],[],[],[]

    @lru_cache(maxsize=32)
    def inner(self,start,perms):
        end = start+20
        assert end<=len(self.y) and start>=34
        train = self.x.iloc[:start-1]
        obs = self.x.iloc[start:end]
        labels,s = library(atoms(train,obs))
        rates = self.y[start:end]
        rng = np.random.default_rng(SEED+start)
        perm = np.array([np.arange(4),*[rng.permutation(4) for _ in range(perms)]])
        shuffled = rates.reshape(4,5)[perm].reshape(len(perm),20)
        n = self.n[start:end]
        scores = auc_from_ranks(weighted_ranks(s,n),shuffled,n)
        return labels,s[1:1+len(labels)],scores

    @lru_cache(maxsize=None)
    def select(self,origin):
        if origin<60 or origin>250:
            raise ValueError("Insufficient history or invalid origin")
        stop = origin-1
        starts = sorted(range(stop-20,33,-20))
        assert starts[-1]+19==origin-2
        reps = 199 if str(origin) in PRIMARY else 0
        trials = [self.inner(t,reps) for t in starts]
        labels = trials[0][0]
        m = len(labels)
        all_auc = np.stack([part[2] for part in trials])
        avg,sd = all_auc.mean(axis=0),all_auc.std(axis=0)
        criterion = avg-.5*sd
        free = np.argsort(-criterion[0,1:1+m],kind="stable")
        fixed = np.argsort(-criterion[0,1+m:],kind="stable")
        keep = diverse(fixed,np.concatenate([part[1] for part in trials],axis=1))
        for kind,indices,offset in [("free",free[:1],1),("anchor",fixed[:1],1+m),("five",keep,1+m)]:
            for order,i in enumerate(indices):
                self.picks.append(dict(origin=origin,fit_end=origin-2,kind=kind,order=order+1,
                                       expression=labels[i],criterion=criterion[0,offset+i],
                                       mean_auc=avg[0,offset+i],baseline=avg[0,0],blocks=len(starts)))
        if reps:
            for family,idx in [("free",1),("anchor",1+m)]:
                best = criterion[:,idx:idx+m].max(axis=1)
                margin = best-criterion[:,0]
                self.audit.append(dict(origin=origin,family=family,expressions=m,windows=len(starts),
                                       criterion=best[0],base=criterion[0,0],improvement=margin[0],
                                       null_median=np.median(best[1:]),null95=np.quantile(best[1:],.95),
                                       null_ge=(best[1:]>=best[0]).sum(),
                                       gain_null_median=np.median(margin[1:]),gain_ge=(margin[1:]>=margin[0]).sum()))
                self.nulls.extend(dict(origin=origin,family=family,permutation=j,best=best[j],gain=margin[j])
                                  for j in range(1,len(best)))
                self.screen.extend(dict(origin=origin,family=family,place=j+1,expression=labels[i],
                                        mean_auc=avg[0,idx+i],criterion=criterion[0,idx+i])
                                   for j,i in enumerate(free if family=="free" else fixed))
        return int(free[0]),int(fixed[0]),keep

    def predict(self,origin,query):
        # query may include in-sample rows for fitting V52. Never update parameters here.
        free,anchor,keep = self.select(origin)
        z = atoms(self.x.iloc[:origin-1],query)
        labels,s = library(z)
        offset = 1+len(labels)
        return pd.DataFrame(dict(B=s[0],D=z["D"],free=s[1+free],anchor=s[offset+anchor],
                                 five=s[offset+np.array(keep)].mean(axis=0)),index=query.index)

    def export(self):
        save(self.audit,OUT/"search_audit.csv")
        save(self.screen,OUT/"leaderboard_train.csv")
        save(self.nulls,OUT/"null.csv")
        save(sorted(self.picks,key=lambda d:d["origin"]),OUT/"selected.csv")


def assess(keys,forecast,out,ref="B"):
    rows,days,sim = [],[],[]
    for period in WINDOWS:
        origin,a,b = TRAIN[period]
        block = Block(*aligned(period,origin,a,b,keys))
        z = forecast(origin,a,b)
        np.testing.assert_array_equal(block.days,z.index)
        assert z.columns[0]==ref and np.isfinite(z.values).all()
        for k,s in z.items():
            w = market_wins(s,block.pairs)
            if k==ref:
                block.wins[k] = w
                block.stats[k] = block.measure(w)
            row = block.compare(k,ref,w)
            rows.append(dict(period=period,**row))
        if period in PRIMARY:
            _,draws = ev.paired_tests({"base":block.wins[ref],**{k:block.wins[k] for k in z}},block.pairs,origin)
            sim.append(draws)
        days.append(z.assign(period=period,actual=block.rate).reset_index())
    folds = pd.DataFrame(rows)
    result = []
    for name,g in folds.groupby("model",sort=False):
        data = g.set_index("period")
        m = data.loc[PRIMARY]
        row = dict(model=name,**m[["pooled","sparse12","gain_pooled","gain_sparse12","gain_far","gain_four"]].mean().to_dict(),
                   wins=(m.gain_pooled>0).sum(),shift=data.loc[SHIFTS].gain_pooled.mean(),
                   frozen=data.loc["frozen","gain_pooled"])
        row["low"],row["high"] = np.quantile(np.mean([d[name] for d in sim],axis=0),[.025,.975])
        result.append(row)
    save(folds,out/"folds.csv")
    save(result,out/"summary.csv")
    save(pd.concat(days),out/"daily.csv")
    print(pd.DataFrame(result).round(6).to_string(index=False),flush=True)


def run():
    keys,x,y,n = inputs()
    search = Search(x,y,n)
    assess(keys,lambda origin,a,b:search.predict(origin,x.loc[a:b]),OUT)
    search.export()
    print(pd.DataFrame(search.audit).round(5).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
