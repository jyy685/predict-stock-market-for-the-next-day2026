"""Analyst edge bursts and price/turnover event time, Train only."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from frozen_v84 import degree, N, CACHE

OUT = Path("Results/V96")
HIST = Path("outputs/v96")
KEY = ["date_enc","Stk_enc","sample_id"]


def read(t):
    assert 0 <= t < 250
    with np.load(CACHE/f"{t}.npz") as z:
        return dict(z)


def roles(edges):
    d = degree(edges)
    i,j = edges//N,edges%N
    a,b = np.where(d[i]>=d[j],i,j),np.where(d[i]>=d[j],j,i)
    select = (d[a]>=5)&(d[a]>=2*d[b])
    hub = np.unique(a[select])
    leaf = np.setdiff1d(b[select],hub)
    return dict(hub=hub,leaf=leaf,other=np.setdiff1d(np.flatnonzero(d),hub),
                all=np.flatnonzero(d)),select


def common(old,new,mask=None):
    ok = np.zeros(N,bool)
    ok[old["nodes"]] = True
    obs = np.zeros(N,bool)
    obs[new["nodes"]] = True
    ok &= obs
    if mask is not None:
        ok &= mask
    return ok


def changes(old,new,prior,now,ok):
    def inc(data,ref):
        k = data["k"]
        return k[ok[k//N]&ok[k%N]&(data["w"]>ref[k])]
    return inc(new,prior),inc(old,now)


def panel(split="Train"):
    if split not in ("Train","Validation"):
        raise ValueError(split)
    v = pd.read_parquet("outputs/v14/"+split+"_features.parquet",columns=KEY+[
        "v_ret","v_gap","v_missing","v_range","v_bounce","v_pullback"])
    r = pd.read_parquet(split+".parquet",columns=KEY+["feature011","feature012"]+["up_lag"+str(i) for i in range(5)])
    t = pd.read_parquet("outputs/v19/"+split+"_node.parquet",columns=KEY+["turn_grid","liq_grid"])
    h = r.merge(v,on=KEY,validate="1:1").merge(t,on=KEY,validate="1:1")
    assert len(h)==len(v)==len(t)==len(r) and "label" not in h
    return h


def valid(g):
    return (g.v_missing==0)&(g.up_lag0>=0)&(g.feature011!=0)&(g.feature012!=0)


def price_matrix():
    f = panel()
    mat = {}
    for t,g in f[valid(f)].groupby("date_enc"):
        r,o,w,u,z = g[["v_ret","v_gap","v_range","up_lag0","feature011"]].to_numpy(float).T
        m = dict(turn=rankdata(z)/len(z),span=rankdata(w)/len(z),jump=rankdata(abs(o))/len(z),
                 up=u,ret=r,gap=o,body=r-o,absret=abs(r))
        for k,v in m.items():
            if k not in mat:
                mat[k] = np.full((250,N),np.nan)
            mat[k][t,g.Stk_enc] = v-v.mean()
    return mat


def run():
    mat = price_matrix()
    keys = list(mat)
    features = np.stack(list(mat.values()),axis=-1)
    np.savez(HIST/"panel.npz",**mat)
    ref = read(0)
    prior = np.zeros(N*N,np.uint8)
    now = np.zeros_like(prior)
    prior[ref["k"]] = ref["w"]
    rows,log = [],[]
    counts = pd.read_csv("Results/V84/dynamics.csv").query("layer=='analyst'").set_index("date_enc")
    archive = {a+"_"+b:np.zeros((250,N),bool) for a in ("add","loss") for b in ("hub","leaf","other","all")}
    for t in range(1,250):
        today = read(t)
        now[today["k"]] = today["w"]
        plus,minus = changes(ref,today,prior,now,common(ref,today))
        assert len(plus)==counts.at[t,"added"]+counts.at[t,"rise"]
        assert len(minus)==counts.at[t,"lost"]+counts.at[t,"fall"]
        for event,edges in [("add",plus),("loss",minus)]:
            role,flag = roles(edges)
            log.append(dict(date_enc=t,event=event,edges=len(edges),oriented=flag.sum(),**{k:len(v) for k,v in role.items()}))
            for name,ids in role.items():
                archive[event+"_"+name][t,ids] = True
                if not (30<=t<=239) or not len(ids):
                    continue
                base = features[t-30:t-10,ids]
                n = np.isfinite(base[:,:,0]).sum(0)
                mean = np.nansum(base,axis=0)/np.maximum(1,n[:,None])
                for lag in range(-10,11):
                    obs = features[t+lag,ids]
                    use = np.isfinite(obs[:,0])&(n>=10)
                    if use.any():
                        diff = (obs[use]-mean[use]).mean(0)
                        rows.append(dict(t=t,event=event,role=name,lag=lag,n=use.sum(),
                             **dict(zip(keys,diff)),**dict(zip(["raw_"+k for k in keys],obs[use].mean(0)))))
        prior[ref["k"]] = 0
        prior,now = now,prior
        ref = today
    np.savez_compressed(HIST/"roles.npz",**archive)
    log = pd.DataFrame(log)
    print(log.groupby("event").mean().round(3))
    log.to_csv(OUT/"events.csv",index=False)
    r = pd.DataFrame(rows)
    r.to_csv(OUT/"daily.csv",index=False)
    stats = []
    for label,sub in [("all",r),("early",r[r.t<135]),("late",r[r.t>=135])]:
        stats.append(sub.groupby(["event","role","lag"]).mean().reset_index().assign(period=label))
    s = pd.concat(stats)
    s.to_csv(OUT/"profile.csv",index=False)
    print(s.query("period=='all' and event=='add' and role=='hub'")[["lag","n"]+keys].round(5).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
