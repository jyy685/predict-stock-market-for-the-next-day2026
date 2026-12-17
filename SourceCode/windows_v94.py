"""Post-validation window length check. No new parameters or candidate."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from peers_v94 import CACHE, N, OUT, snapshot, sector, metrics
from threadpoolctl import threadpool_limits


def run():
    old = pd.read_csv(OUT/"daily.csv", usecols=["period","date_enc","leave","drop","residual","static"])
    graph = pq.ParquetFile("Relation.parquet",read_dictionary=["relation"])
    labels = pd.read_parquet("Train.parquet",columns=["date_enc","label"]).groupby("date_enc").label.agg(["sum","size"])
    rows = []
    for start in range(50,250,25):
        prior = np.zeros(N*N,np.uint8)
        now = np.zeros_like(prior)
        with np.load(CACHE/f"{start-2}.npz") as z:
            ref = dict(z)
        prior[ref["k"]] = ref["w"]
        days = []
        for t in range(start,start+25):
            with np.load(CACHE/f"{t}.npz") as z:
                current = dict(z)
            now[current["k"]] = current["w"]
            days.append(snapshot(current,ref,prior,now,sector(graph,t),None))
            now[current["k"]] = 0
        frame = pd.DataFrame(days)
        check = old[old.period==str(start)].sort_values("date_enc")
        if len(check):
            np.testing.assert_allclose(frame.leave,check.leave.iloc[:25],atol=1e-12,rtol=0)
        p,n = labels.loc[start:start+24].to_numpy().T
        rows.append(dict(start=start,anchor=start-2,**{k:metrics(frame[k].to_numpy(),p,n)["auc"] for k in frame}))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"windows25.csv",index=False)
    print(df.round(5).to_string(index=False))
    print(df.mean().round(6))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
