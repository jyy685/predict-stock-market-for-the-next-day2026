"""Daily feature cache and paired scoring for V47 to V49. No Test input."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import peers_v38 as peer
import cells_v45 as v

CACHE = Path("outputs/v47")
SEED = 470216
ORDER = [peer.stock.INPUTS.index(c) for c in v.STATE]


def features(df):
    peer.stock.guard(df)
    if df.date_enc.nunique()!=1:
        raise ValueError("Expected one daily snapshot")
    good = df.v_missing.eq(0).to_numpy()
    r = df[peer.RETURNS].to_numpy(float)
    x = good[:,None]*r
    m = (x.sum(axis=0)-x)/(good.sum()-good.astype(int))[:,None]
    phi = peer.reaction(r,m,df.v_range.to_numpy(float).clip(.01),
                        df.v_turn.to_numpy(float),df.v_location.to_numpy(float))*good[:,None]
    dense = np.column_stack([df[peer.stock.INPUTS].to_numpy(float),phi])
    assert np.isfinite(dense).all()
    return peer.standardize(dense),dense[:,ORDER+list(range(45,52))]


def setup(split="Train"):
    if split not in ("Train","Validation"):
        raise ValueError("Only historical snapshots")
    CACHE.mkdir(exist_ok=True,parents=True)
    panel = peer.stock.nodes(split)
    dense,raw = [],[]
    for _,f in panel.groupby("date_enc",sort=True):
        x,z = features(f)
        dense.append(x.astype(np.float32))
        raw.append(z)
    np.save(CACHE/(split+"_dense.npy"),np.concatenate(dense))
    np.save(CACHE/(split+"_raw.npy"),np.concatenate(raw))
    panel[v.KEYS].to_parquet(CACHE/(split+"_ids.parquet"),index=False)


def inputs(split="Train"):
    if split not in ("Train","Validation"):
        raise ValueError("Only historical snapshots")
    path = CACHE/(split+"_ids.parquet")
    if not path.exists():
        setup(split)
    keys = pd.read_parquet(split+".parquet",columns=v.KEYS+["label"])
    keys = keys.sort_values(["date_enc","Stk_enc"]).reset_index(drop=True)
    reference = pd.read_parquet(path)
    for k in v.KEYS:
        np.testing.assert_array_equal(keys[k],reference[k])
    assert keys.label.isin([0,1]).all() and keys.sample_id.is_unique
    low,high = (0,249) if split=="Train" else (250,274)
    day = pd.read_parquet("outputs/market_v5/daily.parquet",columns=["date_enc"]+v.CONTEXT,
                          filters=[("date_enc",">=",low),("date_enc","<=",high)]).sort_index()
    if "date_enc" in day:
        day = day.set_index("date_enc").sort_index()
    np.testing.assert_array_equal(day.index,np.arange(low,high+1))
    np.testing.assert_array_equal(day.index,keys.date_enc.unique())
    x,z = [np.load(CACHE/(split+"_"+k+".npy"),mmap_mode="r") for k in ("dense","raw")]
    assert x.shape==(len(keys),52) and z.shape==(len(keys),17)
    return keys,day,x,z


def blocks(keys):
    n = keys.groupby("date_enc",sort=True).size().to_numpy()
    edge = np.r_[0,n.cumsum()]
    return [slice(a,b) for a,b in zip(edge,edge[1:])]


def run_review(ver,keys,predict,names):
    out,cache = Path(f"Results/V{ver}"),Path(f"outputs/v{ver}")
    for path in [out,cache]:
        path.mkdir(parents=True,exist_ok=True)
    def save(origin,first,last):
        scores = predict(origin,first,last)
        assert set(scores)==set(names)
        np.savez(cache/f"scores_{origin}_{first}.npz",**scores)
        return scores
    v.evaluate_windows(keys,save,names,out,cache)
    data = pd.read_csv(out/"folds.csv")
    ref = pd.read_csv(v.OUT/"folds.csv").query("model == 'local'").set_index("period")
    for metric in ["pooled","daily","sparse12","far","gain_four"]:
        data["vs45_"+metric] = data[metric] - data.period.map(ref[metric])
    data.to_csv(out/"compared.csv",index=False,float_format="%.12g",lineterminator="\n")
    return data


if __name__=="__main__":
    with threadpool_limits(limits=1):
        setup()
