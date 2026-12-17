"""Train-only temporal comparison with identical stock support for all graphs."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from frozen_v84 import CACHE, N, degree
from industry_v84 import bootstrap
from flags_v92 import sector
from review_v24 import PRIMARY, SHIFTS, TRAIN
from retrieval_v65 import metrics

OUT = Path("Results/V95")


def read(t):
    assert 0 <= t < 250
    with np.load(CACHE / f"{t}.npz") as data:
        return dict(data)


def evaluate(a, b, c, wa, wb, wc, industry):
    ok = np.zeros(N, bool)
    ok[np.intersect1d(a["nodes"], b["nodes"])] = True
    use = ok[c["nodes"]] & (c["sign"] >= 0)
    node = c["nodes"][use]
    y = c["sign"][use].astype(float)
    ok[:] = False
    ok[node] = True
    g = np.unique(industry[node], return_inverse=True)[1]
    count = np.bincount(g)[g]
    peer = np.divide(np.bincount(g,y)[g]-y, count-1, out=np.full_like(y,y.mean()), where=count>1)

    def higher(z, other):
        k = z["k"]
        keys = k[ok[k//N] & ok[k%N] & (z["w"] > other[k])]
        assert len(keys)
        prob = degree(keys)[node] / (2*len(keys))
        assert abs(prob.sum()-1) < 1e-10
        return peer @ prob

    updated = higher(c, wa) - higher(a, wc)
    stale = higher(b, wa) - higher(a, wb)
    recent = higher(c, wb) - higher(b, wc)
    return dict(n_common=len(node), updated=updated, stale=stale, recent=recent, change=updated-stale)


def run():
    rel = pq.ParquetFile("Relation.parquet",read_dictionary=["relation"])
    groups = {t:sector(rel,t) for t in range(75,250)}
    labels = pd.read_parquet("Train.parquet",columns=["date_enc","label"]).groupby("date_enc").label.agg(["sum","size"])
    rows, days, diff = [], [], []
    for tag in PRIMARY + SHIFTS + ["frozen"]:
        origin, start, end = TRAIN[tag]
        a, b = read(origin-22), read(origin-2)
        wa, wb, wc = [np.zeros(N*N, np.uint8) for _ in range(3)]
        wa[a["k"]] = a["w"]
        wb[b["k"]] = b["w"]
        current = []
        for t in range(start,end+1):
            c = read(t)
            wc[c["k"]] = c["w"]
            current.append(dict(date_enc=t,**evaluate(a,b,c,wa,wb,wc,groups[t])))
            wc[c["k"]] = 0
        frame = pd.DataFrame(current).set_index("date_enc")
        days.append(frame.assign(period=tag, base=origin-22, cutoff=origin-2))
        p,n = labels.loc[frame.index].to_numpy().T
        auc = {k:metrics(frame[k].to_numpy(),p,n)["auc"] for k in ["updated","stale","recent","change"]}
        rows.append(dict(period=tag, **auc, gap=auc["updated"]-auc["stale"]))
        if tag in PRIMARY:
            # Identical date weights for the two scores in every replicate.
            def resample(k):
                return bootstrap(frame[k].to_numpy(),p,n,np.random.default_rng(951216+start))
            diff.append(resample("updated") - resample("stale"))
    pd.concat(days).to_csv(OUT/"daily.csv")
    summary = pd.DataFrame(rows).set_index("period")
    summary.loc["primary_mean"] = summary.loc[PRIMARY].mean()
    summary.loc["shift_mean"] = summary.loc[SHIFTS].mean()
    summary.to_csv(OUT/"folds.csv")
    lo,hi = np.quantile(np.mean(diff,axis=0),[.025,.975])
    pd.DataFrame([dict(low=lo,high=hi)]).to_csv(OUT/"paired.csv",index=False)
    print(summary.round(6).to_string(), lo, hi)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
