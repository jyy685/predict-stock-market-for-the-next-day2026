"""V41. Label-free, one-snapshot economic graph statistics and matched contrasts."""
import argparse

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

OUT = Path("Results/V41")
CACHE = Path("outputs/v41")
REPS, SEED = 24, 410215
LAGS = [f"up_lag{k}" for k in range(5)]
FIELDS = ["date_enc", "Stk_enc", *LAGS, "feature011", "feature012", "feature013"]
CONTROL = ["breadth","mean5","size_gap","industry_sd","pos_intensity","neg_intensity","persistence"]
LAYERS = ("analyst", "holder")


def center(x, cell):
    """Demean columns within nonempty groups."""
    g = csr_matrix((np.ones(len(cell)), (cell, np.arange(len(cell)))))
    means = (g @ x) / np.bincount(cell).clip(1)[:,None]
    return x - means[cell]


def assign(up, cell, day):
    """Real column, then matched randomizations. Unknown flags never enter pools."""
    rng = np.random.default_rng(SEED + day)
    valid = np.flatnonzero(up >= 0)
    base = valid[np.argsort(cell[valid],kind="stable")]
    data = np.zeros((len(up),REPS+1))
    data[valid,0] = up[valid]
    for j in range(1,REPS+1):
        src = valid[np.lexsort((rng.random(len(valid)),cell[valid]))]
        data[base,j] = up[src]
    return data


def directed(i,j):
    return np.r_[i,j],np.r_[j,i]


def nonneighbors(n, cell, src, dst, valid):
    """Count all known direct links, even one-owner links, once per ordered pair."""
    g = cell.max()+1
    take = valid[src] & valid[dst]
    i,j = src[take],dst[take]
    count = np.bincount(cell[valid],minlength=g)
    known = np.bincount(i*g+cell[j],minlength=n*g)
    if np.any(known.reshape(n,g)>count):
        raise ValueError("Duplicate neighbors")
    return count,known,i,j


def contrast(cell, sector, valid, edge, excluded, u):
    """For each recipient i, compare each donor j to controls in j's industry and size.
    Return a linear contrast with exactly zero weight on the recipient itself.
    """
    n, g = len(valid),cell.max()+1
    count,known,ai,aj = excluded
    a,b,w = edge
    i,j = directed(a,b)
    weight = np.tile(w,2)
    k = i*g+cell[j]
    available = count[cell[j]] - known[k]
    good = (sector[i]!=sector[j]) & valid[i] & valid[j] & (available>=2)
    i,j,weight,k,available = [v[good] for v in (i,j,weight,k,available)]
    total = np.bincount(i,weight,minlength=n)
    weight /= 5+total[i]
    scale = np.bincount(k,weight/available,minlength=n*g)
    term = scale[ai*g+cell[aj]]
    keep = term>0
    # All eligible controls receive negative weight, then known links are put back.
    edges = csr_matrix((weight,(i,j)),shape=(n,n))
    restore = csr_matrix((term[keep],(ai[keep],aj[keep])),shape=(n,n))
    groups = csr_matrix(scale.reshape(n,g))
    idx = np.flatnonzero(valid)
    members = csr_matrix((np.ones(len(idx)),(cell[idx],idx)),shape=(g,n))
    x = np.column_stack([np.ones(n),u])
    raw = edges@x - groups@(members@x) + restore@x
    if np.max(np.abs(raw[:,0]))>1e-10:
        raise AssertionError("Unbalanced controls")
    return raw[:,1:],total,len(i)


def markets(day, size, sector, u, valid, lag):
    b = np.array([col[col>=0].mean() for col in lag.T])
    high = valid & (size>=.8)
    low = valid & (size<=.2)
    counts = np.bincount(sector[valid],minlength=sector.max()+1)
    sec = np.bincount(sector[valid],weights=u[valid,0],minlength=len(counts))/counts.clip(1)
    momentum = []
    for now,before in zip(lag.T[:-1],lag.T[1:]):
        a = now[(before==1)&(now>=0)]
        c = now[(before==0)&(now>=0)]
        momentum.append(a.mean()-c.mean() if min(len(a),len(c)) else 0.)
    r = day.feature013.to_numpy(float)
    return np.array([b[0], b.mean(), u[high,0].mean()-u[low,0].mean(), sec[sector[valid]].std(),
                     r[valid & (lag[:,0]==1)].mean(), r[valid & (lag[:,0]==0)].mean(), np.mean(momentum)])


def residualize(x, controls, cell):
    """Project within industry/size cell. Only the stated at-close covariates are used."""
    z = center(controls,cell)
    v = center(x,cell)
    return v-z@(np.linalg.pinv(z)@v)


def lag_sample(signal, good, control, cell):
    v = residualize(signal[good],control[good],cell[good])
    v /= v.std(axis=0).clip(1e-9)
    if not np.isfinite(v).all():
        raise ValueError("Check lagged sample")
    return v


def snapshot(day, table):
    if set(day)!=set(FIELDS) or not day.Stk_enc.is_unique or day.date_enc.nunique()!=1:
        raise ValueError("Expected an unlabeled daily snapshot")
    t = int(day.date_enc.iloc[0])
    if not np.all(table["date_enc"].to_numpy()==t):
        raise ValueError("Relations are from a different date")
    n = len(day)
    ids = pd.Index(day.Stk_enc)
    a,b = [ids.get_indexer(table[key].to_numpy()).astype(np.int32) for key in ["Stk_enc1","Stk_enc2"]]
    weight = table["weight"].to_numpy().astype(float)
    if (a<0).any() or (b<0).any() or (a==b).any() or not np.all(weight>0):
        raise ValueError("Unknown link, self-edge or invalid weight")
    rel = table["relation"].combine_chunks()
    masks = {key:rel.indices.to_numpy()==j for j,key in enumerate(rel.dictionary.to_pylist())}
    assert set(masks)=={"industry","analyst","shareholder"}
    ind = masks["industry"]
    network = csr_matrix((np.ones(ind.sum(),np.int8),(a[ind],b[ind])),shape=(n,n))
    groups, sector = connected_components(network,directed=False)
    pop = np.bincount(sector)
    if not np.all(network.data==1) or 2*ind.sum()!=np.dot(pop,pop-1):
        raise ValueError("Industry graph is not a union of cliques")
    size = (rankdata(day.feature012)-.5)/n
    cell = 5*sector+(5*size).astype(np.int32)
    lag = day[LAGS].to_numpy(float)
    assert np.isin(lag,[-1,0,1]).all()
    valid = lag[:,0]>=0
    u = assign(lag[:,0],cell,t)
    ctrl = markets(day,size,sector,u,valid,lag)
    e = np.zeros_like(u)
    e[valid] = center(u[valid],cell[valid])
    # Stable union of both relationship layers. Remove within-industry links as
    # the donor pools are always outside the recipient industry.
    outside = (~ind)&(sector[a]!=sector[b])
    keys = np.unique(np.minimum(a[outside],b[outside])*n+np.maximum(a[outside],b[outside]))
    excluded = nonneighbors(n,cell,*directed(keys//n,keys%n),valid)
    hist = lag[:,1:]
    prior = ((hist==1).sum(axis=1)+.5)/((hist>=0).sum(axis=1)+1)
    controls = [size,rankdata(day.feature011)/n,rankdata(day.feature013)/n,
                np.clip(day.feature013.to_numpy(float),-4,4),prior]
    diag = dict(date_enc=t,n=n,components=groups,cliques=(pop>1).sum(),isolates=(pop==1).sum(),miss=int((~valid).sum()),
                holder_total=int(masks["shareholder"].sum()))
    market, lags = [], []
    for kind,take in zip(LAYERS,[masks["analyst"],masks["shareholder"]&(weight>=2)]):
        i,j,w = a[take],b[take],np.log1p(weight[take])
        matrix = csr_matrix((np.tile(w,2),directed(i,j)),shape=(n,n))
        strength = np.asarray(matrix.sum(axis=1)).ravel()
        rank = (rankdata(strength)-.5)/n
        controls.append(rank)
        core = (rank[valid] @ e[valid])/(rank[valid].std()*valid.sum())
        total = valid.astype(float)@(matrix@valid.astype(float))
        sync = np.sum(e*(matrix@e),axis=0)*valid.sum()/(total*np.sum(e**2,axis=0))
        market.extend([core,sync,sync*(ctrl[0]-.5)])
        signal,mass,pairs = contrast(cell,sector,valid,(i,j,w),excluded,u)
        eligible = (lag[:,0]==0)&(mass>0)
        lags.append((signal,eligible))
        diag.update({kind+"_edges":len(i),kind+"_coverage":np.mean(strength>0),
                     kind+"_density":2*len(i)/(n*(n-1)),kind+"_usable_directed":pairs,
                     kind+"_matched_zero":eligible.sum(),kind+"_zero_share":eligible.sum()/(lag[:,0]==0).sum(),
                     kind+"_core_size_corr":np.corrcoef(rank,size)[0,1],
                     kind+"_raw_core_gap":u[valid&(rank>=2/3),0].mean()-u[valid&(rank<=1/3),0].mean()})
    control = np.column_stack(controls)
    out = dict(stk=day.Stk_enc.to_numpy(),market=np.stack(market),control=ctrl)
    for kind,(signal,good) in zip(LAYERS,lags):
        out["idx_"+kind] = np.flatnonzero(good)
        out["z_"+kind] = lag_sample(signal,good,control,cell).astype(np.float32)
    if not np.isfinite(out["market"]).all() or not np.isfinite(ctrl).all():
        raise ValueError("Missing market data")
    return diag,out


def worker(args):
    split,days = args
    with threadpool_limits(limits=1):
        panel = pq.ParquetFile(split+".parquet")
        rel = pq.ParquetFile("Relation.parquet",read_dictionary=["relation"])
        rows = []
        for t in days:
            ix = t if split=="Train" else t-250
            day = panel.read_row_group(ix,columns=FIELDS,use_threads=False).to_pandas().sort_values("Stk_enc")
            if day.date_enc.min()!=t:
                raise ValueError("Unexpected date ordering")
            info,out = snapshot(day,rel.read_row_group(t,use_threads=False))
            np.savez(CACHE/f"day{t}.npz",**out)
            rows.append(info)
        return rows


def run(split,workers):
    days = list(range(250) if split=="Train" else range(250,275))
    OUT.mkdir(exist_ok=True,parents=True)
    CACHE.mkdir(exist_ok=True,parents=True)
    chunks = [(split,days[i:i+5]) for i in range(0,len(days),5)]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for item in pool.map(worker,chunks):
            rows.extend(item)
            if len(rows)%50==0 or len(rows)==len(days):
                print(split,len(rows),flush=True)
    pd.DataFrame(rows).to_csv(OUT/f"coverage_{split}.csv",index=False,float_format="%.10g")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split",choices=["Train","Validation"],default="Train")
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    run(args.split,args.workers)
