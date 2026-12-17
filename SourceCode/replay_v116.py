"""Feature selection stress tests. Nothing from Validation."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from alarms_v114 import predict
from extreme_v108 import flags,auc,MAIN,evaluate
from gate_v111 import ranks,splits,data
OUT=Path("Results/V116")


def top3(z,labels):
    p=labels.sum(1,keepdims=True)
    a=(labels.astype(float)@rankdata(z,axis=0)-p*(p+1)/2)/p/(z.shape[0]-p)-.5
    idx=np.argsort(-abs(a),axis=1,kind="stable")[:,:3]
    return idx,np.sign(np.take_along_axis(a,idx,axis=1))


def forecast(x,f,tr,te):
    val=np.column_stack([ranks(f.loc[tr,k],f[k]) for k in f])
    a=flags(x.y.to_numpy())
    signals=[]
    selections=[]
    for mode in ("risk","direction"):
        ids=tr.to_numpy()
        if mode=="direction":
            ids=ids[a[ids]!=0]
        y=(a[ids]!=0) if mode=="risk" else (a[ids]>0)
        j,s=top3(val[ids],y[None])
        signals.append(.5+((val[te][:,j[0]]-.5)*s[0]).mean(1))
        selections.append(" ".join(("+" if sg>0 else "-")+f.columns[v] for v,sg in zip(j[0],s[0])))
    return signals,selections


def null(x,f,tr,te,ref):
    rng=np.random.default_rng(1161216)
    val=np.column_stack([ranks(f.loc[tr,k],f.loc[te,k]) for k in f])
    a=flags(x.loc[te,"y"].to_numpy())
    out=[]
    for mode in ["risk","direction"]:
        m=np.ones(len(a),bool) if mode=="risk" else a!=0
        y=(a[m]!=0) if mode=="risk" else (a[m]>0)
        when=te.to_numpy()[m]
        idx=np.tile(np.arange(len(y)),(3000,1))
        for t in MAIN:
            g=np.where((when>=t)&(when<t+50))[0]
            blocks=[g[j:j+5] for j in range(0,len(g),5)]
            if mode=="risk":
                for k in range(1,len(idx)):
                    idx[k,g]=np.concatenate([blocks[j] for j in rng.permutation(len(blocks))])
            else:
                idx[1:,g]=g[rng.random((len(idx)-1,len(g))).argsort(1)]
        labels=y[idx]
        v=val[m]
        j,s=top3(v,labels)
        sc=((v[:,j]-.5)*s[None]).mean(2).T
        n=y.sum()
        metric=((rankdata(sc,axis=1)*labels).sum(1)-n*(n+1)/2)/n/(len(y)-n)
        orig=auc(y,ref[mode].to_numpy()[m])
        out.append(dict(name=mode,actual_fixed=orig,best3=metric[0],null_mean=metric[1:].mean(),
                  null95=np.quantile(metric[1:],.95),fraction=np.mean(metric[1:]>=orig-1e-12)))
    return pd.DataFrame(out)


def run():
    x,f=data()
    f=f.loc[:,f.nunique()>1]
    base=x.index[(x.index<=98)&(flags(x.b)==0)]
    days=x.index[(x.index>=100)&(flags(x.b)==0)]
    ref=predict(f,base,days,"joint")
    r=null(x,f,base,days,ref)
    r.to_csv(OUT/"selection_bias.csv",index=False)
    print(r.to_string(index=False))
    daily=[]
    choices=[]
    for t,tr,te in splits(x):
        if t not in MAIN:
            continue
        for mode in ("fixed99","expand"):
            (e,d),selected=forecast(x,f,base if mode=="fixed99" else tr,te)
            choices.append(dict(period=t,mode=mode,event=selected[0],direction=selected[1]))
            daily.append(pd.DataFrame(dict(period=t,mode=mode,risk=e,direction=d),index=te))
        daily.append(ref.loc[te,["risk","direction"]].assign(period=t,mode="posthoc"))
    frame=pd.concat(daily)
    frame.to_csv(OUT/"daily.csv")
    pd.DataFrame(choices).to_csv(OUT/"choices.csv",index=False)
    rows=[]
    for tag,u in list(frame.groupby("period"))+[("main",frame)]:
        for name,g in u.groupby("mode"):
            rows.append(dict(period=tag,mode=name,**evaluate(x.loc[g.index],g.risk,g.direction,g.risk*(2*g.direction-1))))
    s=pd.DataFrame(rows)
    s.to_csv(OUT/"summary.csv",index=False)
    print(s.round(5).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
