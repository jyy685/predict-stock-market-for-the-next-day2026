"""Exploratory only. Test the analyst early-minus-last contrast once, without retuning."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import evaluate_v43 as ev
from strategy_v43 import tail_gap


def raw_contrast(keys):
    daily = []
    for t,idx in keys.groupby("date_enc",sort=True).indices.items():
        with np.load(ev.CACHE/f"day{t}.npz") as f:
            z = f["delta"][:,:,1,:].astype(float)
            complete = f["usable"][:,:,1]==4
            direction = f["control"][:,1]
            np.testing.assert_array_equal(keys.Stk_enc.to_numpy()[idx],f["stk"])
        y = keys.label.to_numpy()[idx]
        direct = z[:,:,1]-z[:,:,0]
        for d in [-1,1]:
            take = direction==d
            success = (y[take]==(d==1)).astype(float)
            gap = tail_gap(direct[take],complete[take],success)
            e = tail_gap(z[take,:,1],complete[take],success)
            r = tail_gap(z[take,:,0],complete[take],success)
            for j in range(len(gap)):
                daily.append(dict(date_enc=t,shuffle=j,sign=d,complete_gap=gap[j],complete_difference=e[j]-r[j]))
    table = pd.DataFrame(daily)
    return table.groupby(["date_enc","shuffle"],as_index=False).mean().drop(columns="sign")


def investigate(keys):
    df = pd.read_csv(ev.OUT/"diagnostics_Train.csv")
    stats = df[df.layer=="analyst"].copy()
    stats["difference"] = stats.early_gap-stats.recent_gap
    stats = stats.merge(raw_contrast(keys),on=["date_enc","shuffle"],validate="1:1")
    summaries = []
    for period,a,b in [("early",0,99),("100",100,149),("150",150,199),("200",200,249),("rolling",100,249)]:
        part = stats[stats.date_enc.between(a,b)]
        for metric in ("difference","complete_difference","complete_gap"):
            data = part.pivot(index="date_enc",columns="shuffle",values=metric).to_numpy()
            diff = data[:,0]-data[:,1:].mean(axis=1)
            for block in ([5,10,20] if period=="rolling" else [5]):
                if block==5:
                    w = ev.draws(len(data))/len(data)
                else:
                    n = len(data)
                    start = np.random.default_rng(431215+block).integers(0,n,(4000,(n+block-1)//block))
                    ids = ((start[:,:,None]+np.arange(block))%n).reshape(len(start),-1)[:,:n]
                    w = np.zeros((len(ids),n))
                    np.add.at(w,(np.arange(len(ids))[:,None],ids),1/n)
                lo,hi=np.quantile(w@data[:,0],[.025,.975])
                dlo,dhi=np.quantile(w@diff,[.025,.975])
                summaries.append(dict(period=period,metric=metric,block=block,mean=data[:,0].mean(),low=lo,high=hi,
                                      null_mean=data[:,1:].mean(),excess=diff.mean(),excess_low=dlo,excess_high=dhi,
                                      beats=(data[:,0].mean()>data[:,1:].mean(axis=0)).sum()))
    ev.save(summaries,"analyst_contrast")
    print(pd.DataFrame(summaries).query("period=='rolling'").round(6).to_string(index=False),flush=True)


def main():
    keys,x,xx,xy = ev.read(False)
    investigate(keys)
    models = ["analyst_time"]
    folds,null,sim = [],[],[]
    for period in ev.MAIN+ev.ALT+["frozen"]:
        f,n,_,_,s = ev.review(period,keys,x,xx,xy,models)
        folds.extend(f)
        null.extend(n)
        if period in ev.MAIN:
            sim.append(s)
    ev.save(folds,"contrast_folds")
    ev.save(null,"contrast_null")
    summary = ev.summarize(pd.DataFrame(folds),pd.DataFrame(null),sim,models)
    ev.save(summary,"contrast_summary")
    print(summary.round(7).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
