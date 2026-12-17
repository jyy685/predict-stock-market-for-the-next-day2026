"""V32. Separate the common size of advances and declines from legacy dispersion."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

import dispersion_v12 as old
import price_v14 as price

pa.set_cpu_count(2)
pa.set_io_thread_count(2)
ROOT = Path("Results/V32")
CACHE = Path("outputs/v32")
RECORD = Path("experiments/amplitude_v32.json")
KEYS = ["date_enc","Stk_enc","sample_id"]
RAW = ["feature001","feature002","feature003","feature011","feature013","feature014","up_lag0"]
B = ["breadth","distance","flat_share","log_count"]
Z = list(old.CORE)
INPUT = B+Z+["A"]
SEED, REPS, CAP = 20261232, 48, .08


def amplitude(move, flag, missing):
    """Mean log of the two separately upper-censored mean absolute moves."""
    ticks = np.rint(np.asarray(move)/price.TICK).astype(int)
    lag = np.asarray(flag)
    masked = np.asarray(missing,bool)
    if (ticks.ndim!=1 or ticks.shape!=lag.shape or ticks.shape!=masked.shape
            or not np.isfinite(lag).all() or not np.isfinite(move).all()
            or np.max(abs(ticks*price.TICK-move))>1e-8):
        raise ValueError("Invalid price panel")
    known = lag>=0
    if not np.isin(lag[known],[0,1]).all() or not known.any():
        raise ValueError("Unknown direction code")
    keep = ~masked & known & (np.abs(ticks)<15000) & ((ticks>0)==(lag==1))
    r = ticks[keep]*price.TICK
    up, down = r[r>0], -r[r<0]
    if min(len(up),len(down))<2:
        raise ValueError("Both directions must be represented")
    mean = lambda x: float(np.minimum(x,np.quantile(x,.9)).mean())
    pu,pd_ = mean(up),mean(down)
    breadth = np.mean(lag[known]==1)
    return dict(breadth=breadth,distance=abs(breadth-.5),flat_share=np.mean(r==0),
                log_count=np.log(len(up)/len(down)),mean_up=pu,mean_down=pd_,
                A=.5*(np.log(pu)+np.log(pd_)),rising=len(up),falling=len(down),
                flat=int((r==0).sum()),dropped=int((~keep).sum()))


def snapshot(frame):
    if list(frame)!=RAW or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Expected only the seven raw explanatory fields")
    o,h,l,_,r,_,flag = frame.to_numpy(float).T
    keep = (o!=0)&(h!=0)&(l!=0)&(r!=0)
    inferred = price.estimate(o[keep],r[keep],flag[keep])
    move = np.zeros(len(r))
    move[keep] = price.infer(o[keep],r[keep],inferred)[0]
    return amplitude(move,flag,~keep)


def dispersion(raw):
    """Recreate legacy IQRs and the sample standard deviation in source precision."""
    if list(raw)!=["date_enc",*RAW]:
        raise ValueError("Unexpected dispersion inputs")
    g = raw.groupby("date_enc")
    fields = {}
    for name,col in zip(Z[:2],["feature013","feature011"],strict=True):
        fields[name] = g[col].quantile(.75)-g[col].quantile(.25)
    fields[Z[2]] = g.feature014.std()
    return pd.DataFrame(fields)


def history(split="Train"):
    if split not in ("Train","Validation"):
        raise ValueError("Only specified historical splits are supported")
    first,last = (0,249) if split=="Train" else (250,274)
    panel = pd.read_parquet(split+".parquet",columns=KEYS+RAW+["label"],use_threads=False)
    panel = panel.sort_values(KEYS[:2]).reset_index(drop=True)
    if (panel.duplicated(KEYS[:2]).any() or panel.sample_id.duplicated().any()
            or not panel.label.isin([0,1]).all()):
        raise ValueError("Invalid snapshot keys or labels")
    np.testing.assert_array_equal(panel.date_enc.unique(),np.arange(first,last+1))
    raw = panel[["date_enc",*RAW]]
    base = dispersion(raw)
    archive = pd.read_parquet("outputs/market_v5/daily.parquet",columns=Z,use_threads=False,
                              filters=[("date_enc",">=",first),("date_enc","<=",last)])
    np.testing.assert_array_equal(base.index,archive.index)
    for k in Z:
        np.testing.assert_array_equal(base[k],archive[k])
    rows = []
    for date,g in raw.groupby("date_enc"):
        rows.append(dict(date_enc=int(date),n=len(g),**snapshot(g[RAW])))
    data = pd.DataFrame(rows).set_index("date_enc").join(base)
    np.testing.assert_array_equal(data.n,data[["rising","falling","flat","dropped"]].sum(axis=1))
    keys = panel[KEYS+["label"]].copy()
    return data, keys.groupby("date_enc").label.mean().rename("rate"), keys


def valid(x):
    if (list(x)!=INPUT or x.empty or not x.index.is_unique or not x.index.is_monotonic_increasing
            or not np.isfinite(x.to_numpy()).all()):
        raise ValueError("Expected dated, unlabelled B, Z and A fields")


def ranks(x,reference):
    return np.column_stack([old.empirical(x[name],v) for name,v in zip(Z,reference,strict=True)])


@dataclass
class Projection:
    center: np.ndarray
    scale: np.ndarray
    coeff: np.ndarray
    intercept: float
    aux: np.ndarray
    residual_sd: float
    beta: float

    @classmethod
    def fit(cls,control,a,y):
        center,scale = control.mean(axis=0),control.std(axis=0)
        if scale.min()<=1e-10:
            raise ValueError("Constant control")
        x = (control-center)/scale
        n = len(y)
        intercept = float(y.mean())
        coef = np.linalg.solve(x.T@x+n*np.eye(x.shape[1]),x.T@(y-intercept))
        design = np.column_stack([np.ones(n),x])
        aux = np.linalg.lstsq(design,a,rcond=None)[0]
        v = a-design@aux
        sd = v.std()
        if sd<=1e-10:
            raise ValueError("No independent amplitude variation")
        z = v/sd
        np.testing.assert_allclose(design.T@z/n,0,atol=1e-10,rtol=0)
        beta = np.dot(z,y-intercept)/(2*n)
        return cls(center,scale,coef,intercept,aux,sd,float(beta))

    def predict(self,control,a):
        x = (control-self.center)/self.scale
        residual = a-self.aux[0]-x@self.aux[1:]
        return self.intercept+x@self.coeff,residual,self.beta*residual/self.residual_sd


@dataclass
class Model:
    origin: int
    reference: tuple
    breadth: Projection
    conditional: Projection

    def predict(self,x):
        valid(x)
        if x.index.min()<self.origin:
            raise ValueError("Forecast before the requested origin")
        b,z,a = x[B].to_numpy(),ranks(x,self.reference),x.A.to_numpy()
        bscore,u,du = self.breadth.predict(b,a)
        bzscore,v,dv = self.conditional.predict(np.column_stack([b,z]),a)
        shared = self.breadth.beta*(u-v)/self.breadth.residual_sd
        return pd.DataFrame(dict(B=bscore,BA=bscore+du,legacy=z.mean(axis=1),
                                 BZ=bzscore,BZA=bzscore+dv,z_chg=z[:,0],z_turn=z[:,1],z_liq=z[:,2],
                                 u=u,v=v,du=du,shared=shared,dv=dv,shift=adjustment(dv),
                                 shift_breadth=adjustment(du),shift_shared=adjustment(shared)),
                            index=x.index)


def fit_prefix(origin,history,target):
    valid(history)
    if (not 10<=origin<=250 or not isinstance(target,pd.Series)
            or not history.index.equals(target.index) or not np.array_equal(history.index,np.arange(origin-1))
            or not target.between(0,1).all()):
        raise ValueError("Expected Train dates 0 through origin minus two")
    reference = tuple(np.sort(history[c].to_numpy()) for c in Z)
    b,z,a = history[B].to_numpy(),ranks(history,reference),history.A.to_numpy()
    y = target.to_numpy(float)
    short = Projection.fit(b,a,y)
    long = Projection.fit(np.column_stack([b,z]),a,y)
    _,u,_ = short.predict(b,a)
    _,v,_ = long.predict(np.column_stack([b,z]),a)
    np.testing.assert_allclose(np.mean(u*u),np.mean(v*v)+np.mean((u-v)**2),atol=1e-11,rtol=0)
    return Model(origin,reference,short,long)


def adjustment(x):
    return np.clip(2*np.asarray(x,float),-CAP,CAP)


def apply_shift(day,score,prediction):
    """Return shifted row scores, using only the frozen conditional effect."""
    if not prediction.index.is_unique or not np.isin(day,prediction.index).all():
        raise ValueError("Missing or duplicate forecast date")
    if list(prediction)!=["shift"] or not np.isfinite(prediction.to_numpy()).all():
        raise ValueError("A single finite shift per date is required")
    delta = prediction.loc[day,"shift"].to_numpy()
    score = np.asarray(score,float)
    if (score.ndim!=1 or score.shape!=delta.shape or np.max(abs(delta))>CAP+1e-12
            or not np.isfinite(score).all()):
        raise ValueError("Invalid baseline scores or shift")
    return score+delta
