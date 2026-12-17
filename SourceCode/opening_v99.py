"""Does the opening premium contain industry/size/degree independent information?"""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scipy.stats import rankdata
from event_v96 import read, roles, changes, common, panel, valid, N, HIST, degree
from response_v98 import scoring, interval
from review_v24 import PRIMARY, SHIFTS, TRAIN
from flags_v92 import bins

OUT=Path("Results/V99")


def compute(curr,old,prior,now,ind,g,rng):
    good=valid(g)&(g.up_lag1>=0)
    h=g[good].sort_values("Stk_enc")
    node=h.Stk_enc.to_numpy()
    gap,sz,pre,turn=h[["v_gap","feature012","up_lag1","feature011"]].to_numpy(float).T
    dg=degree(curr["k"])[node]
    edges=changes(old,curr,prior,now,common(old,curr))
    w=np.zeros((2,N))
    for j,e in enumerate(edges):
        ids,_=roles(e)
        for key,sgn in [("leaf",1),("hub",-1)]:
            i=np.intersect1d(node,ids[key])
            assert len(i)>0
            w[j,i]=sgn/len(i)
    weight=w[:,node].mean(0)
    cell=ind[node]*25+bins(sz,5)*5+bins(dg,5)
    mean=np.bincount(cell,gap)[cell]/np.bincount(cell)[cell]
    def lin(x):
        z=rankdata(x)
        z=z-z.mean()
        return z@gap/abs(z).sum()
    result=dict(main=weight@gap,explained=weight@mean,residual=weight@(gap-mean),
             ranked=weight@rankdata(gap)/len(gap),prior=weight@pre,size=lin(sz),
             degree=lin(dg),turn=lin(turn),raw=gap.mean(),direction=weight@np.sign(gap))
    # Permute just the weighted observations by sorting uniformly within cells.
    ix=(cell[None,:]+rng.random((99,len(cell)))).argsort(1)[:,np.argsort(cell,kind="stable").argsort()]
    assert np.all(cell[ix]==cell)
    null=gap[ix]@weight
    result.update({f"null{i}":v for i,v in enumerate(null)})
    return result


def run():
    groups=np.load(HIST/"industry.npy")
    inputs={t:g for t,g in panel().groupby("date_enc") if t>=75}
    watch=pd.read_csv("Results/V98/daily.csv",usecols=["period","date_enc","fixed_add_gap","fixed_loss_gap"])
    watch=watch.set_index(["period","date_enc"])
    rows=[]
    for tag in PRIMARY+SHIFTS+["frozen"]:
        start,a,b=TRAIN[tag]
        old=read(start-2)
        prior=np.zeros(N*N,np.uint8)
        prior[old["k"]]=old["w"]
        now=np.zeros_like(prior)
        for t in range(a,b+1):
            curr=read(t)
            now[curr["k"]]=curr["w"]
            result=compute(curr,old,prior,now,groups[t],inputs[t],np.random.default_rng(991216+t))
            now[curr["k"]]=0
            assert abs(result["main"]+watch.loc[(tag,t)].mean())<1e-12
            rows.append(dict(period=tag,date_enc=t,**result))
    f=pd.DataFrame(rows)
    s=scoring(f,OUT)
    null=s.index.str.startswith("null")
    lo,hi=interval(f,"main")
    wins=int((s.loc[null,"auc"]<s.loc["main","auc"]).sum())
    pd.DataFrame([dict(wins=wins,low=lo,high=hi)]).to_csv(OUT/"check.csv",index=False)
    print(s[~null].round(6).to_string(),wins,lo,hi)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
