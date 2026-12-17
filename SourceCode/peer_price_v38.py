"""Orthogonal price-residual model and walk-forward scoring for V38."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from threadpoolctl import threadpool_limits

import peers_v38 as network
import volatility_v33 as timebase

CACHE = Path("outputs/v38")
OUT = Path("Results/V38")
RECORD = Path("experiments/peer_price_v38.json")
WINDOWS = dict(timebase.WINDOWS)
ROLLING, OFFSETS = timebase.ROLLING,timebase.OFFSETS
MAIN, BASE = "increment","V21"
SAME, JOINT = "price","full"
FAKE_I = [f"inc_fake{i}" for i in range(network.SHUFFLES)]
FAKE_F = [f"full_fake{i}" for i in range(network.SHUFFLES)]
CANDIDATES = [BASE,MAIN,SAME,JOINT,"opposite","price_alone","full_alone",*FAKE_I,*FAKE_F]
PENALTY = dict(base=.10,projection=.0001,extra=.25)
WEIGHT = .25
FIRST = 50
STRIDE = 25


def save(df,name):
    OUT.mkdir(exist_ok=True,parents=True)
    df.to_csv(OUT/name,index=False,float_format="%.12f",lineterminator="\n")


@dataclass
class Linear:
    base: np.ndarray
    projection: np.ndarray
    extra: np.ndarray
    scale: float
    relative_sd: np.ndarray


@dataclass
class Fitted:
    graph: network.Graph
    linear: Linear
    dates: int


class Moments:
    """Add date-weighted second moments so multiple prefixes can share earlier fits."""
    def __init__(self,k):
        self.days = 0
        p,q = len(network.X_NAMES),len(network.Z_NAMES)
        self.xx = np.zeros((p,p))
        self.xy = np.zeros(p)
        self.covered_xx = np.zeros((k,p,p))
        self.covered_xy = np.zeros((k,p))
        self.xz = np.zeros((k,p,q))
        self.zz = np.zeros((k,q,q))
        self.zy = np.zeros((k,q))

    def add(self,d,y):
        x,z = d.x,d.z
        y = np.asarray(y,float)
        if (y.shape!=(len(x),) or not np.isin(y,[0,1]).all() or y.std()<1e-10
                or len(z)!=len(self.zz)):
            raise ValueError("Invalid daily target or design")
        y = (y-y.mean())/y.std()
        w = 1./len(y)
        all_xx,all_xy = (x.T@x)*w,(x.T@y)*w
        self.xx += all_xx
        self.xy += all_xy
        for j,m in enumerate(d.active):
            missing = x[~m]
            self.covered_xx[j] += all_xx-(missing.T@missing)*w
            self.covered_xy[j] += all_xy-(missing.T@y[~m])*w
            self.xz[j] += (x.T@z[j])*w
            self.zz[j] += (z[j].T@z[j])*w
            self.zy[j] += (z[j].T@y)*w
        self.days += 1

    def estimate(self):
        if self.days<1:
            raise ValueError("No training days")
        def solve(a,b,key):
            return np.linalg.solve(a+np.eye(len(a))*self.days*PENALTY[key],b)
        base = solve(self.xx,self.xy,"base")
        scale = float(np.sqrt(base@self.xx@base/self.days))
        if scale<=1e-10:
            raise ValueError("Unidentified price score")
        projection,extra,relative = [],[],[]
        for j,xz in enumerate(self.xz):
            xx,xy = self.covered_xx[j],self.covered_xy[j]
            c = solve(xx,xz,"projection")
            # Q=Z-XC on covered rows, zero elsewhere. All matrices sum equal-day averages.
            qq = self.zz[j]-xz.T@c-c.T@xz+c.T@xx@c
            qr = self.zy[j]-c.T@xy-(xz.T-c.T@xx)@base
            beta = solve(qq,qr,"extra")
            projection.append(c)
            extra.append(beta)
            relative.append(float(np.sqrt(max(0.,beta@qq@beta/self.days))/scale))
        return Linear(base,np.stack(projection),np.stack(extra),scale,np.asarray(relative))


def train_prefixes(frame,y,stops,controls=False):
    """Build each training-day graph before its own 25-day block, then freeze the forecast graph."""
    network.stock.guard(frame)
    stops = sorted(set(stops))
    dates = frame.date_enc.to_numpy(int)
    y = np.asarray(y)
    if (not stops or min(stops)<73 or max(stops)>249 or dates.max()!=max(stops)
            or not np.array_equal(np.unique(dates),np.arange(max(stops)+1))
            or len(y)!=len(frame) or not np.isin(y,[0,1]).all()):
        raise ValueError("Expected aligned complete Train prefixes ending at the last cutoff")
    edge = np.r_[0,np.bincount(dates).cumsum()]
    moments = Moments(1+network.SHUFFLES if controls else 1)
    graphs = {}
    for date in range(FIRST,max(stops)+1):
        if date%STRIDE==0:
            if date not in graphs:
                graphs[date] = network.construct(frame.iloc[:edge[date-1]],controls)
            g = graphs[date]
        if g.stop!=(date//STRIDE)*STRIDE-2:
            raise AssertionError("Invalid block boundary")
        part = slice(edge[date],edge[date+1])
        moments.add(network.design(g,frame.iloc[part]),y[part])
        if date in stops:
            graphs[date+2] = network.construct(frame.iloc[:edge[date+1]],controls)
            yield Fitted(graphs[date+2],moments.estimate(),moments.days)


def fit(frame,y):
    """Fit a single graph without controls or I/O, from a labeled historical prefix."""
    stop = int(frame.date_enc.max())
    return next(train_prefixes(frame,y,[stop]))


def predict_components(params,d):
    base = d.x@params.base
    out = []
    for j,mask in enumerate(d.active):
        extra = d.z[j]@params.extra[j]-d.x@(params.projection[j]@params.extra[j])
        extra[~mask] = 0.
        out.append(extra)
    return base,np.stack(out)


def zscore(x):
    if x.std()<=1e-12:
        raise ValueError("Need a nonconstant daily stock score")
    return (x-x.mean())/x.std()


def combine(level,extra,scale,prior):
    prior = np.asarray(prior,float)
    if prior.shape!=level.shape or not np.isfinite(prior).all():
        raise ValueError("Unaligned V21 benchmark")
    old = zscore(prior)
    def shift(delta):
        return prior.mean()+prior.std()*zscore(old+WEIGHT*delta/scale)
    scores = {BASE:prior,MAIN:shift(extra[0]),SAME:shift(level),JOINT:shift(level+extra[0]),
              "opposite":shift(-extra[0]),"price_alone":zscore(level),
              "full_alone":zscore(level+extra[0])}
    for j,r in enumerate(extra[1:]):
        scores[FAKE_I[j]],scores[FAKE_F[j]] = shift(r),shift(level+r)
    return scores


def stock_scores(model,day):
    """Score one complete snapshot without labels or scores from other models."""
    inputs = network.design(model.graph,day)
    level,extra = predict_components(model.linear,inputs)
    return level,extra,inputs


def apply(model,day,prior):
    level,extra,_ = stock_scores(model,day)
    return combine(level,extra,model.linear.scale,prior)[MAIN]


def cache_period(name,model,frame,y):
    if name not in WINDOWS or WINDOWS[name][2]>249:
        raise ValueError("Only declared Train windows")
    origin,first,last = WINDOWS[name]
    if model.graph.stop!=origin-2 or model.dates!=origin-2-FIRST+1:
        raise ValueError("Wrong forecast cutoff")
    np.testing.assert_array_equal(frame.date_enc.unique(),np.arange(first,last+1))
    with np.load(Path("outputs/v21")/f"{name}.npz") as ref:
        np.testing.assert_array_equal(ref["date"],frame.date_enc)
        np.testing.assert_array_equal(ref["label"],y)
        prior = ref[BASE]
    result = {k:[] for k in CANDIDATES}
    tracking = []
    for date,index in frame.groupby("date_enc",sort=True).indices.items():
        level,extra,inputs = stock_scores(model,frame.iloc[index])
        scores = combine(level,extra,model.linear.scale,prior[index])
        for k in CANDIDATES:
            result[k].append(scores[k])
        for i,tag in enumerate(["market",*network.LAYERS]):
            errors = dict(zip(network.FAMILIES,inputs.errors[i],strict=True))
            info = {}
            if i:
                info = dict(covered=inputs.active[i-1].mean(),peers=inputs.counts[i-1].mean(),
                            adjustment_sd=WEIGHT*extra[i-1].std()/model.linear.scale)
            tracking.append(dict(period=name,date=int(date),kind=tag,**errors,**info))
    arrays = {k:np.concatenate(x) for k,x in result.items()}
    np.testing.assert_array_equal(arrays[BASE],prior)
    path = CACHE/f"{name}.tmp.npz"
    np.savez_compressed(path,date=frame.date_enc.to_numpy(),stop=model.graph.stop,**arrays)
    path.replace(CACHE/f"{name}.npz")
    return tracking


def run():
    CACHE.mkdir(exist_ok=True,parents=True)
    frame = network.stock.nodes("Train")
    y = timebase.truth(frame)
    stops = sorted({k-2 for k,_,_ in WINDOWS.values()})
    use = frame.date_enc<=max(stops)
    diagnostics,coefficients,tracking = [],[],[]
    for m in train_prefixes(frame.loc[use],y[use],stops,controls=True):
        diagnostics.extend(m.graph.diagnostics)
        for j,tag in enumerate(network.LAYERS):
            b = dict(zip(network.Z_NAMES,m.linear.extra[j],strict=True))
            coefficients.append(dict(stop=m.graph.stop,kind=tag,days=m.dates,scale=m.linear.scale,
                                     relative_sd=m.linear.relative_sd[j],**b))
        for k,(origin,a,c) in WINDOWS.items():
            if m.graph.stop==origin-2:
                select = frame.date_enc.between(a,c)
                tracking.extend(cache_period(k,m,frame.loc[select],y[select]))
                print(k,m.graph.stop,m.dates,m.linear.relative_sd.round(5),flush=True)
    save(pd.DataFrame(diagnostics),"graph.csv")
    save(pd.DataFrame(coefficients),"coefficients.csv")
    save(pd.DataFrame(tracking),"tracking.csv")


if __name__=="__main__":
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with threadpool_limits(limits=3):
        run()
