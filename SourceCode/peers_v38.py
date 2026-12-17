"""Sparse price benchmarks, built on historical returns and estimated without self-links."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

import ordinal_v27 as stock

RETURNS = ["v_ret","v_gap","v_intra"]
FAMILIES = ["return","gap","intraday"]
ACTIONS = ["relative_ret","relative_gap","relative_intra","repair","common","turnover","extreme"]
X_NAMES = [*stock.INPUTS,*("market_"+s for s in ACTIONS)]
Z_NAMES = [*("peer_"+s for s in FAMILIES),*("change_"+s for s in ACTIONS)]
NEIGHBORS = 12
MIN_ACTIVE = 6
PRIOR = 4.
SEED = 381215
SHUFFLES = 4
LAYERS = ["real",*(f"fake{i}" for i in range(SHUFFLES))]


@dataclass
class Graph:
    stop: int
    names: pd.Index
    active: np.ndarray
    cell: np.ndarray
    edges: np.ndarray
    diagnostics: list


@dataclass
class Design:
    x: np.ndarray
    z: np.ndarray
    active: np.ndarray
    errors: np.ndarray
    counts: np.ndarray


def rearrange(edges, cell, seed):
    """Conjugating a graph by a matched permutation preserves self-exclusion and degree counts."""
    rng = np.random.default_rng(seed)
    order = np.arange(len(edges))
    for value in np.unique(cell[cell>=0]):
        indices = np.flatnonzero(cell==value)
        order[indices] = rng.permutation(indices)
    np.testing.assert_array_equal(cell,cell[order])
    out = np.full_like(edges,-1)
    out[order] = np.where(edges>=0,order[edges],-1)
    if np.any(out==np.arange(len(out))[:,None]):
        raise AssertionError("Invalid self edge")
    return out,order


def construct(train, controls=False):
    """Use only historical dates available at the forecast cutoff."""
    stock.guard(train)
    t = train.date_enc.to_numpy(int)
    stop = int(t.max())
    if stop<48 or stop>249 or not np.array_equal(np.unique(t),np.arange(stop+1)):
        raise ValueError("Expected a complete historical price prefix")
    ids, rows = np.unique(train.Stk_enc.to_numpy(),return_inverse=True)
    n = len(ids)
    if n<=NEIGHBORS:
        raise ValueError("Insufficient historical stocks")
    good = train.v_missing.eq(0).to_numpy()
    values = train.v_ret.to_numpy(float)
    coverage = np.bincount(rows,weights=good,minlength=n)
    size = np.bincount(rows,weights=good*train.v_size.to_numpy(),minlength=n)/coverage.clip(1)
    daily = np.bincount(t,weights=good)
    if daily.min()<2:
        raise ValueError("No valid historical price cross-section")
    residual = (values-(np.bincount(t,weights=values*good)/daily)[t])*good
    volatility = np.sqrt(np.bincount(rows,weights=residual**2,minlength=n)/coverage.clip(1))
    sd = np.sqrt(np.bincount(t,weights=residual**2)/daily)
    clipped = np.clip(residual/sd[t].clip(1e-8),-3.,3.)
    center = np.bincount(rows,weights=clipped,minlength=n)/coverage.clip(1)
    history = np.zeros((n,stop+1),dtype=float)
    history[rows,t] = (clipped-center[rows])*good
    rms = np.linalg.norm(history,axis=1)
    active = (coverage>=max(30,.70*(stop+1)))&(rms>1e-8)
    if active.sum()<=NEIGHBORS:
        raise ValueError("Too few eligible neighbors")
    history /= rms[:,None].clip(1e-8)
    sim = history@history.T
    np.fill_diagonal(sim,-np.inf)
    sim[:,~active] = -np.inf
    sim[~active,:] = -np.inf
    top = np.argpartition(sim,n-NEIGHBORS,axis=1)[:,-NEIGHBORS:]
    similarity = np.take_along_axis(sim,top,axis=1)
    eligible = similarity>0
    true = np.where(eligible,top,-1).astype(np.int32)
    del sim
    size_band = np.searchsorted(np.quantile(size[active],np.arange(1,10)/10),size)
    risk_band = np.searchsorted(np.quantile(volatility[active],[.25,.5,.75]),volatility)
    cell = np.where(active,4*size_band+risk_band,-1)
    edges = [true]
    perms = [np.arange(n)]
    if controls:
        for i in range(SHUFFLES):
            fake,perm = rearrange(true,cell,SEED+stop*100+i)
            edges.append(fake)
            perms.append(perm)
    checks = []
    for label,adj,perm in zip(LAYERS[:len(edges)],edges,perms,strict=True):
        if (adj==np.arange(n)[:,None]).any() or (adj[~active]>=0).any():
            raise ValueError("Invalid peer mapping")
        i,j = np.nonzero(adj>=0)
        dest = adj[i,j]
        shared = (true[i]==dest[:,None]).any(axis=1)
        checks.append(dict(graph_stop=stop,kind=label,stocks=n,eligible=int(active.sum()),edges=len(dest),
                           moved=np.mean(perm[active]!=np.arange(n)[active]),overlap=shared.mean(),
                           edge_similarity=np.mean(np.sum(history[i]*history[dest],axis=1)),
                           size_distance=np.mean(np.abs(size[i]-size[dest])),
                           volatility_distance=np.mean(np.abs(volatility[i]-volatility[dest]))))
    return Graph(stop,pd.Index(ids),active,cell,np.stack(edges),checks)


def benchmarks(g, day):
    """Compute broad and local benchmarks from current quotes only. Both exclude the recipient."""
    if day.date_enc.nunique()!=1 or day.date_enc.iloc[0]<g.stop+2:
        raise ValueError("Expected a single complete date after a one-day embargo")
    if not day.Stk_enc.is_unique or stock.FORBIDDEN.intersection(day):
        raise ValueError("Duplicate or labeled observations")
    valid = day.v_missing.eq(0).to_numpy()
    if valid.sum()<2:
        raise ValueError("A market benchmark needs two valid prices")
    r = day[RETURNS].to_numpy(float)
    if not np.isfinite(r).all():
        raise ValueError("Nonfinite returns")
    price = r*valid[:,None]
    market = (price.sum(axis=0)-price)/(valid.sum()-valid.astype(int))[:,None]
    rows = g.names.get_indexer(day.Stk_enc)
    present = rows>=0
    # Historical and current universes can both change. The extra row is a missing sentinel.
    index = np.full(len(g.names)+1,-1,dtype=int)
    index[rows[present]] = np.flatnonzero(present)
    source = index[g.edges[:,rows]]
    source[:,~present] = -1
    if (source==np.arange(len(day))[None,:,None]).any():
        raise ValueError("A pricing peer contains the evaluated stock")
    visible = (source>=0)&valid[source]
    count = visible.sum(axis=2)
    covered = (count>=MIN_ACTIVE)&valid[None,:]
    total = (price[source]*visible[...,None]).sum(axis=2)
    local = (total+PRIOR*market[None,:,:])/(count+PRIOR)[...,None]
    local = np.where(covered[...,None],local,market[None,:,:])
    return r,valid,market,local,covered,count


def reaction(r,ref,width,turn,location):
    """Relative surprise, signed gap repair, common movement, and activity interactions."""
    e = r-ref
    gap = np.sign(e[...,1])
    repair = gap*np.minimum(np.abs(e[...,1]),np.maximum(-gap*e[...,2],0.))
    sign = np.sign(r[...,0])
    common = sign*np.minimum(np.abs(r[...,0]),np.maximum(sign*ref[...,0],0.))
    actions = np.stack([repair,common,e[...,0]*(turn-.5),np.abs(e[...,0])*location],axis=-1)
    return np.concatenate([np.tanh(e/width[...,None]),actions],axis=-1)


def standardize(x):
    """A separate clipped standardization for each date. Constant columns are exactly zero."""
    u = x-x.mean(axis=0)
    z = np.clip(u/np.sqrt(np.mean(u**2,axis=0)).clip(1e-8),-4.,4.)
    return z-z.mean(axis=0)


def design(graph, day):
    stock.guard(day)
    r,good,market,peers,active,counts = benchmarks(graph,day)
    width = day.v_range.to_numpy(float).clip(.01)
    turn,loc = day.v_turn.to_numpy(float),day.v_location.to_numpy(float)
    market_phi = reaction(r,market,width,turn,loc)*good[:,None]
    peer_phi = reaction(r[None,:,:],peers,width,turn,loc)
    x = standardize(np.column_stack([day[stock.INPUTS].to_numpy(float),market_phi]))
    z = np.concatenate([peers-market,peer_phi-market_phi],axis=2)
    for j,obs in enumerate(active):
        if obs.any():
            z[j,obs] = standardize(z[j,obs])
        z[j,~obs] = 0.
    refs = np.concatenate([market[None,:,:],peers],axis=0)
    cost = np.mean((refs[:,good,:]-r[None,good,:])**2,axis=1)
    if not np.isfinite(x).all() or not np.isfinite(z).all():
        raise ValueError("Invalid price features")
    return Design(x,z,active,cost,counts)
