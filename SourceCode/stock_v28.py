"""同日相近股票的后续方向差。匹配只使用已知信息，标签在匹配完成后取出。"""
import numpy as np
import pandas as pd

from events_v28 import TRAIN, SEED, DIRECTION, CASES, ROLL, percentage
from dispersion_v12 import bootstrap_counts


def historical(key,panel):
    if key not in TRAIN or panel["date"].max()>249:
        raise ValueError("Only the seven training windows are included")
    _,a,b = TRAIN[key]
    ix = (panel["date"]>=a)&(panel["date"]<=b)
    block = {k:v[ix] for k,v in panel.items()}
    with np.load(f"outputs/v21/{key}.npz") as data:
        base = data["V21"]
        np.testing.assert_array_equal(data["label"],block["label"])
        np.testing.assert_array_equal(data["date"],block["date"])
    np.testing.assert_array_equal(np.unique(block["date"]),np.arange(a,b+1))
    if not np.isfinite(base).all() or base.shape!=block["label"].shape:
        raise ValueError("Misaligned V21 cache")
    block["base"] = base
    return block


def proximity(moves,ranks,turn,size,eligible,events):
    a = np.flatnonzero(events>0)
    b = np.flatnonzero(eligible)
    if len(b)==0 or len(a)==0:
        return a[:0],b[:0]
    order = np.lexsort([size[b],turn[b],ranks[b],moves[b]])
    b = b[order]
    indices,pairs = [],[]
    for j in range(0,len(a),128):
        group = a[j:j+128,None]
        dx = abs(moves[group]-moves[b])
        dr = abs(ranks[group]-ranks[b])
        metric = dx/.01 + dr/.10 + abs(turn[group]-turn[b]) + abs(size[group]-size[b])
        metric[(dx>.01+1.e-12)|(dr>.10+1.e-12)] = np.inf
        usable = np.isfinite(metric.min(axis=1))
        indices.append(group[usable,0])
        pairs.append(b[metric.argmin(axis=1)[usable]])
    return np.concatenate(indices),np.concatenate(pairs)


def day_contrast(day,d,key):
    events,control,move,turn,size = [day[k] for k in ("case","control","move","turnover","size")]
    ranks = percentage(day["base"])
    a,b = proximity(move,ranks,turn,size,control,events)
    # Only evaluate the already-fixed matches now.
    y = day["label"].astype(float)
    records = []
    for c,category in enumerate(["all"]+CASES):
        sub = np.ones(len(a),bool) if c==0 else events[a]==c
        count = int((events>0).sum() if c==0 else (events==c).sum())
        left,right = a[sub],b[sub]
        record = dict(period=key,date_enc=d,category=category,total=count,
                      pairs=len(left),controls=len(np.unique(right)))
        if len(left):
            response = y[left]-y[right]
            direction = DIRECTION[events[left]]
            # Descriptive stress check only. Give each distinct matched control
            # equal total weight on its day, regardless of its number of uses.
            _,inverse,frequency = np.unique(right,return_inverse=True,return_counts=True)
            signed = direction*response
            collapsed = np.bincount(inverse,weights=signed)/frequency
            record.update(signed=np.mean(signed),gap=np.mean(response),
                          by_control=collapsed.mean(),max_reuse=frequency.max(),
                          signed_balanced=collapsed.mean() if len(frequency)>1 else np.nan,
                          event_rate=y[left].mean(),control_rate=y[right].mean(),
                          move_error=abs(move[left]-move[right]).mean(),
                          rank_error=abs(ranks[left]-ranks[right]).mean(),
                          turnover_error=abs(turn[left]-turn[right]).mean(),
                          size_error=abs(size[left]-size[right]).mean(),
                          delta_move=np.mean(direction*(move[left]-move[right])),
                          delta_rank=np.mean(direction*(ranks[left]-ranks[right])))
        records.append(record)
    return records


def matched(panel):
    data = []
    for key in ROLL:
        snap = historical(key,panel)
        _,start,stop = TRAIN[key]
        ix = np.searchsorted(snap["date"],np.arange(start,stop+2))
        for d,lo,hi in zip(range(start,stop+1),ix,ix[1:]):
            day = {k:v[lo:hi] for k,v in snap.items()}
            data.extend(day_contrast(day,d,key))
    return pd.DataFrame(data)


def stock_summary(records):
    rows = []
    for category,g in records.groupby("category",sort=False):
        draws,results = [],[]
        for i,key in enumerate((*ROLL,"rolling")):
            z = g if key=="rolling" else g[g.period==key]
            if key=="rolling":
                signed = np.mean(results)
                sims = np.mean(draws,axis=0)
            else:
                signed = z.signed.mean()
                boot = bootstrap_counts(len(z),SEED+300+i,reps=3000)
                den = boot@z.signed.notna().astype(float).to_numpy()
                sims = np.divide(boot@z.signed.fillna(0).to_numpy(),den,
                                 out=np.full(len(boot),np.nan),where=den>0)
                results.append(signed)
                draws.append(sims)
            low,high = (np.nanquantile(sims,[.025,.975]) if np.isfinite(sims).any()
                         else (np.nan,np.nan))
            rows.append(dict(period=key,category=category,total=z.total.sum(),
                             pairs=z.pairs.sum(),controls=z.controls.sum(),
                             coverage=z.pairs.sum()/max(1,z.total.sum()),
                             days=int((z.pairs>0).sum()),signed=signed,lo=low,hi=high,
                             gap=z.gap.mean(),event_rate=z.event_rate.mean(),
                             control_rate=z.control_rate.mean(),move_error=z.move_error.mean(),
                             rank_error=z.rank_error.mean(),turnover_error=z.turnover_error.mean(),
                             size_error=z.size_error.mean(),delta_move=z.delta_move.mean(),
                             delta_rank=z.delta_rank.mean()))
    result = pd.DataFrame(rows)
    overall = result[result.category=="all"].set_index("period")
    x = overall.loc["rolling"]
    trigger = bool(x.days>=50 and x.pairs>=200 and (overall.loc[list(ROLL),"signed"]>0).all()
                   and x.signed>.02 and x.lo>0)
    return result,trigger


def stock_variant(base,dates,events):
    adjusted = np.empty_like(base,dtype=float)
    for value in np.unique(dates):
        ix = dates==value
        raw = base[ix]
        score = (raw-raw.mean())/raw.std()+.25*DIRECTION[events[ix]]
        adjusted[ix] = raw.mean()+raw.std()*(score-score.mean())/score.std()
        np.testing.assert_allclose([adjusted[ix].mean(),adjusted[ix].std()],
                                   [raw.mean(),raw.std()],rtol=0,atol=1.e-10)
    return adjusted
