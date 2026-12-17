"""Controlled magnitude perturbation. Historical references remain unchanged."""
from pathlib import Path
import pandas as pd
import numpy as np
from gate_v111 import data,splits
from alarms_v114 import predict,measure
from extreme_v108 import MAIN
OUT=Path("Results/V120")
MAG=["gap_width","ret_abs","span"]


def run():
    x,f=data()
    records=[]
    for t,tr,te in splits(x):
        if t not in MAIN:
            continue
        for k in [.5,1.,2.]:
            v=f.copy()
            v.loc[te,MAG]*=k
            for normalized in [False,True]:
                z=v.copy()
                if normalized:
                    z["gap_width"]/=z.span
                    z["ret_abs"]/=z.span
                g=predict(z,tr,te,"joint")
                records.append(g.assign(period=t,normalized=normalized,multiple=k))
    frame=pd.concat(records)
    frame.to_csv(OUT/"daily.csv")
    prior=pd.read_csv("Results/V114/daily.csv",index_col=0)
    q=prior[(prior.name=="joint")&prior.period.isin(["100","150","200"])]
    rows=[]
    for norm,g in frame.groupby("normalized"):
        base=g[g.multiple==1]
        if not norm:
            np.testing.assert_allclose(base.score,q.loc[base.index,"score"],atol=1e-12,rtol=0)
        for k,h in g.groupby("multiple"):
            assert h.index.equals(base.index)
            assert np.array_equal(h.alert,q.loc[h.index,"alert"])
            if norm:
                np.testing.assert_allclose(h.score,base.score,atol=1e-12,rtol=0)
            rows.append(dict(normalized=norm,multiple=k,up_calls=h.bull.sum(),switched=(h.bull!=base.bull).sum(),
                             **measure(h,x.loc[h.index])))
    r=pd.DataFrame(rows)
    r.to_csv(OUT/"summary.csv",index=False)
    print(r.round(5).to_string(index=False))
    a=pd.read_csv("Results/V118/retrospective.csv").query("mixed")
    p=[]
    for k in ["opening","open_half","body","body_half"]:
        for side,g in a.groupby("target"):
            p.append(dict(phase=k,side=side,n=len(g),weak=(g[k]<.5).sum(),strong=(g[k]>.5).sum(),ties=(g[k]==.5).sum()))
    print(pd.DataFrame(p).to_string(index=False))
    pd.DataFrame(p).to_csv(OUT/"base_rates.csv",index=False)


if __name__=="__main__":
    run()
