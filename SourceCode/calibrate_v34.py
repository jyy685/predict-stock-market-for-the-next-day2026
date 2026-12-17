"""估值零点的早期无标签审计。相邻日连接只存在于初始 0–73 日。"""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import spearmanr

OUT = Path("Results/V34")
CACHE = Path("outputs/v34")
MANIFEST = Path("experiments/style_v34.json")
SEED = 2026121534
REPS = 100
KEYS = ["sample_id","Stk_enc","date_enc"]
PRICE = ["v_ret","v_missing"]
NAMES = ["PE","PB","PCF","PS","size"]
VAL = [f"feature{k:03d}" for k in (7,8,9,10,12)]
LAGS = [f"up_lag{i}" for i in range(5)]
RAW = [*VAL,*LAGS,*PRICE]
TRAIN = {"100":(100,100,149),"150":(150,150,199),"200":(200,200,249),
         "frozen":(100,150,249),**{f"offset_{k}":(k,k,k+49) for k in (75,125,175)}}
ROLL = ("100","150","200")
OFFSETS = ("offset_75","offset_125","offset_175")


def save(frame,name,index=False):
    OUT.mkdir(exist_ok=True,parents=True)
    frame.to_csv(OUT/(name+".csv"),index=index,lineterminator="\n",float_format="%.17g")


def raw(split="Train"):
    if split!="Train":
        raise ValueError("Training inputs only")
    pa.set_cpu_count(2)
    pa.set_io_thread_count(1)
    def parquet(path,cols):
        return pq.read_table(path,columns=cols,use_threads=False).to_pandas(use_threads=False)
    frame = parquet("Train.parquet",KEYS+VAL+LAGS+["label"])
    frame = frame.sort_values(["date_enc","Stk_enc"]).reset_index(drop=True)
    source = parquet("outputs/v14/Train_features.parquet",KEYS+PRICE)
    for k in KEYS:
        np.testing.assert_array_equal(source[k],frame[k])
    if len(frame)!=794935 or frame.sample_id.duplicated().any() or frame.duplicated(KEYS[1:]).any():
        raise ValueError("Unexpected training coverage")
    np.testing.assert_array_equal(np.unique(frame.date_enc),np.arange(250))
    if not np.isin(frame[LAGS].to_numpy(),[-1,0,1]).all():
        raise ValueError("Unknown history flag")
    frame[PRICE] = source[PRICE]
    y = frame.pop("label").to_numpy()
    if not np.isin(y,[0,1]).all() or not np.isfinite(frame[RAW].to_numpy()).all():
        raise ValueError("Nonfinite observation or unexpected label")
    return frame,y


def fit_zero(x,y,r):
    if len(x)<1000 or len(x)!=len(y) or len(x)!=len(r):
        raise ValueError("Insufficient common support for early calibration")
    design = np.column_stack([np.ones(len(x)),x*(1+r),r])
    use = np.ones(len(x),bool)
    for iteration in range(12):
        coefs = np.linalg.lstsq(design[use],y[use],rcond=None)[0]
        a,b,c = coefs
        zero = a-c
        err = abs(y-design@coefs)/np.maximum(abs(y-zero),1.e-4)
        use = err<=np.quantile(err,max(.65,.97-.06*iteration))
    if b<=0:
        raise ValueError("Signs of the two daily scales must coincide")
    return zero,err


def approximate(z,k):
    """Estimate zero exclusively from one-day nonzero values and frozen constants."""
    low = np.nanmin(z,axis=0)
    mid = np.nanmedian(z,axis=0)
    if np.any(mid<=low):
        raise ValueError("Insufficient spread")
    return low-k*(mid-low)


def intervals(x,seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(0,len(x),size=(3000,(len(x)+4)//5))
    choices = ((a[:,:,None]+np.arange(5))%len(x)).reshape(3000,-1)[:,:len(x)]
    return np.quantile(np.median(x[choices],axis=1),[.025,.975])


def calibrate(g):
    if list(g)!=KEYS+VAL+PRICE or g.date_enc.min()!=0 or g.date_enc.max()!=73:
        raise ValueError("Only early non-outcome fields may calibrate the zero proxy")
    g = g.set_index(["date_enc","Stk_enc"]).sort_index()
    np.testing.assert_array_equal(g.index.unique(level=0),np.arange(74))
    if g.index.duplicated().any():
        raise ValueError("Duplicate observation in early calibration")
    audit = []
    paired = {}
    for d in range(1,74):
        before,now = g.loc[d-1],g.loc[d]
        r = now.v_ret.to_numpy(float)
        good = (now.v_missing.to_numpy()==0)&(abs(r)<.15)
        for field,name in zip(VAL,NAMES):
            x = before[field].reindex(now.index).to_numpy(float)
            y = now[field].to_numpy(float)
            repeat = good&(x!=0)&(y!=0)&np.isfinite(x)
            zero,err = fit_zero(x[repeat],y[repeat],r[repeat])
            visible = np.where((y!=0)&good,y,np.nan)
            low = np.nanmin(visible)
            mid = np.nanmedian(visible)
            k = (low-zero)/(mid-low)
            audit.append(dict(day=d,field=name,n=int(np.isfinite(visible).sum()),matched=int(repeat.sum()),
                              inferred_zero=zero,min_z=low,median_z=mid,k=k,
                              below=int((visible<zero).sum()),negative_z=int((visible<0).sum()),
                              fit_1e3=(err<1.e-3).mean(),fit_3e5=(err<3.e-5).mean(),
                              median_error=np.median(err)))
            paired[d,name] = (x[repeat],y[repeat],r[repeat])
    rows = pd.DataFrame(audit)
    result = []
    for index,name in enumerate(NAMES):
        block = rows[rows.field==name]
        early = block.loc[block.day<=36,"k"].median()
        lo,hi = intervals(block.k.to_numpy(),SEED+index+2000)
        k = block.k.median()
        for i in block.index:
            z = rows.loc[i]
            x,y,r = paired[int(z.day),name]
            if z.day<=36:
                continue
            approx = z.min_z-early*(z.median_z-z.min_z)
            candidate = (y-approx)/(1+r)
            ideal = (y-z.inferred_zero)/(1+r)
            rows.loc[i,"oos_error"] = abs(approx-z.inferred_zero)/(z.median_z-z.min_z)
            rows.loc[i,"raw_prev_rho"] = spearmanr(x,y).statistic
            rows.loc[i,"adjusted_prev_rho"] = spearmanr(x,candidate).statistic
            rows.loc[i,"vs_pair_zero_rho"] = spearmanr(candidate,ideal).statistic
        block = rows[rows.field==name]
        result.append(dict(field=name,history=73,fit_k=k,k_lo=lo,k_hi=hi,first_k=early,
                           k_min=block.k.min(),k_max=block.k.max(),n=block.n.sum(),
                           below=block.below.sum(),negative_z=block.negative_z.sum(),
                           fit_1e3=block.fit_1e3.mean(),fit_3e5=block.fit_3e5.mean(),
                           median_oos_error=block.oos_error.median(),worst_oos_error=block.oos_error.max(),
                           raw_prev_rho=block.raw_prev_rho.mean(),
                           adjusted_prev_rho=block.adjusted_prev_rho.mean(),
                           vs_pair_zero_rho=block.vs_pair_zero_rho.mean()))
    summary = pd.DataFrame(result)
    valid = (summary.below.eq(0)&summary.k_lo.gt(0)&summary.vs_pair_zero_rho.gt(.999))
    if not valid.all():
        raise ValueError("The early calibration is suitable for diagnosis only")
    return summary.fit_k.to_numpy(),summary,rows
