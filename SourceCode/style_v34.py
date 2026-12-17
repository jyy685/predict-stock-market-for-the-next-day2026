"""同日估值偏好、前四日风格交互和组内置换。没有次日标签或既有分数。"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from calibrate_v34 import VAL, LAGS, RAW, KEYS, PRICE, REPS, SEED, CACHE, save, calibrate, raw, approximate

XCOLS = ["breadth","avg_prior","momentum","complete","A","J","raw","all4"]
MIN_CELL = 8


def centered(x,group):
    x = np.asarray(x,dtype=float)
    if x.ndim==1:
        x = x[:,None]
    rank = pd.DataFrame(x).groupby(group,sort=False).rank(method="average").to_numpy()
    size = np.bincount(group)[group,None]
    return (rank-.5)/size-.5


def orthogonal(w,x,group):
    """Remove the within-cell size effect. Estimated separately for each retained cell."""
    num = np.bincount(group,weights=w*x)
    den = np.bincount(group,weights=x*x)
    coef = np.divide(num,den,out=np.zeros_like(num),where=den>1.e-15)
    return w-coef[group]*x


def normalized(w):
    norm = np.sqrt(np.mean(w*w))
    if norm<1.e-8:
        raise ValueError("No within-group support")
    return w/norm


def shuffle_weights(y,sizes,rng):
    """Shuffle the same-day direction within cells, preserving each cell's number of rises."""
    starts = np.r_[0,np.cumsum(sizes)]
    counts = np.add.reduceat(y,starts[:-1])
    perm = np.empty((REPS,len(y)),np.int8)
    for start,stop,n in zip(starts,starts[1:],counts):
        random_order = np.argsort(rng.random((REPS,stop-start)),axis=1)
        perm[:,start:stop] = random_order<n
    np.testing.assert_array_equal(np.add.reduceat(perm,starts[:-1],axis=1),
                                  np.broadcast_to(counts,(REPS,len(sizes))))
    return perm


def snapshot(g,k,rng):
    if (list(g)!=RAW or not np.isfinite(g.to_numpy()).all() or
            np.shape(k)!=(5,) or min(k)<=0 or not np.isin(g[LAGS].to_numpy(),[-1,0,1]).all()):
        raise ValueError("Only approved daily fields are permitted")
    # Sort on observables for fixed permutation draws, never on IDs or dates.
    g = g.sort_values(RAW,kind="stable")
    z = g[VAL].to_numpy(float)
    flag = g[LAGS].to_numpy(np.int16)
    move = g.v_ret.to_numpy(float)
    known = flag>=0
    breadth = (flag==1).sum(axis=0)/known.sum(axis=0)
    visible = z!=0
    priced = (g.v_missing.to_numpy()==0)&(abs(move)<.15)
    conflict = priced&known[:,0]&((move>0)!=(flag[:,0]==1))
    eligible = (priced&(~conflict)&known.all(axis=1)&visible[:,4]&
                (visible[:,:4].sum(axis=1)>=2))
    price_input = np.where(priced[:,None]&visible,z,np.nan)
    zero = approximate(price_input,k)
    adjusted = (price_input-zero)/(1+move[:,None])
    above = adjusted>np.nanmean(adjusted,axis=0)
    sign = np.where(visible[:,:4],1+above[:,:4],0)
    status = sign[eligible]@(3**np.arange(4))
    size = adjusted[eligible,4]
    bins = np.floor(5*(rankdata(size)-.5)/len(size)).astype(int)
    active = flag[eligible]
    history = active[:,1:].sum(1)
    label_today = active[:,0]
    key = (5*status+bins)*5+history
    keep = np.bincount(key)[key]>=MIN_CELL
    pick = np.flatnonzero(keep)
    pick = pick[np.argsort(key[pick],kind="stable")]
    code,group,sizes = np.unique(key[pick],return_inverse=True,return_counts=True)
    if len(code)<5 or sizes.min()<MIN_CELL:
        raise ValueError("Insufficient cells")
    h = history[pick].astype(float)
    y = label_today[pick]
    all_four = visible[eligible,:4].all(axis=1)
    complete = all_four[pick]
    val = adjusted[eligible][pick,:4]
    nominal = price_input[eligible][pick,:4]
    cap = size[pick]
    if not np.array_equal(np.isfinite(val),np.isfinite(nominal)):
        raise ValueError("Mismatched observed valuation set")
    ranks = centered(np.column_stack([cap,val,nominal]),group)
    sr = ranks[:,0]
    def make(part):
        v = np.nanmean(part,axis=1)
        return normalized(orthogonal(v,sr,group))
    w = make(ranks[:,1:5])
    raw_w = make(ranks[:,5:])
    hbar = np.average(h,weights=w*w)
    joint = normalized(w*(h-hbar))
    w4 = normalized(w[complete])
    # Recombine h cells when measuring the standalone momentum preference.
    _,coarse = np.unique(key[pick]//5,return_inverse=True)
    cap2 = centered(cap,coarse)[:,0]
    momentum = h-(np.bincount(coarse,weights=h)/np.bincount(coarse))[coarse]
    pm = normalized(orthogonal(momentum,cap2,coarse))
    weights = np.column_stack([w,joint])
    stats = dict(n=len(g),known=int(known[:,0].sum()),priced=int(priced.sum()),
                 conflicts=int(conflict.sum()),eligible=int(eligible.sum()),used=len(y),
                 used_all4=int(complete.sum()),cells=len(code),max_cell=int(sizes.max()),
                 hbar=hbar,coverage=len(y)/len(g),breadth=breadth[0],avg_prior=breadth[1:].mean(),
                 complete=all_four.mean(),momentum=np.mean(pm*y),A=np.mean(w*y),J=np.mean(joint*y),
                 raw=np.mean(raw_w*y),all4=np.mean(w4*y[complete]),adj_raw_rho=np.mean(w*raw_w),
                 w_j=np.mean(w*joint),j_rms=np.sqrt(np.mean(joint*joint)),w_rms=np.sqrt(np.mean(w*w)))
    for i,name in enumerate(("pe","pb","pcf","ps")):
        stats["zero_"+name] = int((~visible[:,i]).sum())
        stats["belowmean_"+name] = int((z[:,i]<0).sum())
    total_err,cap_err = [],[]
    for a,b,key_ in ((w,sr,group),(joint,sr,group),(raw_w,sr,group),(pm,cap2,coarse)):
        total_err.append(np.abs(np.bincount(key_,weights=a)).max())
        cap_err.append(np.abs(np.bincount(key_,weights=a*b)).max())
    stats["weight_error"] = max(total_err)
    stats["size_error"] = max(cap_err)
    if max(stats["weight_error"],stats["size_error"],abs(stats["w_j"]))>1.e-8:
        raise AssertionError("Nonzero common or size exposures")
    null = shuffle_weights(y,sizes,rng)@weights/len(y) if rng is not None else None
    return stats,null


def extract():
    frame,y = raw()
    k,summary,audit = calibrate(frame.loc[frame.date_enc<=73,KEYS+VAL+PRICE])
    save(summary,"calibration")
    save(audit,"calibration_days")
    rng = np.random.default_rng(SEED)
    rows,draws,sensitivity = [],[],[]
    for d,ix in frame.groupby("date_enc",sort=True).indices.items():
        g = frame.iloc[ix][RAW]
        stats,null = snapshot(g,k,rng)
        # Label-free sensitivity only. Alternative positions never reach fit_predict.
        for tag in ("k_lo","k_hi"):
            alternative,_ = snapshot(g,summary[tag].to_numpy(),None)
            sensitivity.append(dict(date_enc=int(d),bound=tag,used=alternative["used"],
                                    A=alternative["A"],J=alternative["J"],momentum=alternative["momentum"],
                                    gap_A=alternative["A"]-stats["A"],gap_J=alternative["J"]-stats["J"]))
        if d==0:
            shuffled = g.sample(frac=1,random_state=SEED)
            again,ctrl = snapshot(shuffled,k,np.random.default_rng(SEED))
            np.testing.assert_allclose(list(stats.values()),list(again.values()),atol=1.e-11,rtol=0.)
            np.testing.assert_array_equal(ctrl,null)
        rows.append(dict(date_enc=int(d),**stats,positives=int(y[ix].sum()),rate=y[ix].mean()))
        draws.append(null)
    days = pd.DataFrame(rows).set_index("date_enc")
    dates = frame.date_enc.to_numpy()
    draws = np.stack(draws)
    if draws.shape!=(250,REPS,2) or not np.isfinite(draws).all():
        raise ValueError("Missing within-cell controls")
    CACHE.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(CACHE/"Train_style.npz",date=dates,label=y,null=draws)
    save(days,"Train_style",index=True)
    save(pd.DataFrame(sensitivity),"zero_sensitivity")
    return days,draws,dates,y
