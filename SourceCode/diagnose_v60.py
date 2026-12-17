"""Post-hoc attribution only, never export predictions from the split-label check."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from integrate_v60 import OUT,CACHE,PRIMARY,data,moments,response,basis,write,ev

def run():
    keys,_,x,_=data.inputs()
    stats=moments(keys,x)
    raw,_,vx,_=data.inputs("Validation")
    days=[]
    intervals=[]
    for tag in PRIMARY+["validation"]:
        val=tag=="validation"
        start=250 if val else int(tag)
        coef=response(stats,start-1)
        sl=data.blocks(raw if val else keys)
        t=pd.read_csv(OUT/("validation_days.csv" if val else "daily.csv"))
        t=t[t.period.astype(str)==tag].reset_index(drop=True)
        with np.load("outputs/v21/"+tag+".npz") as a:
            y,d,v=a["label"],a["date"],a["V21"]
        with np.load(CACHE/(tag+'.npz')) as a:
            p,q,f,r=a["point"],a["integral"],a["fixed"],a["rank_integral"]
        days0,cnt=np.unique(d,return_counts=True)
        np.testing.assert_array_equal(days0,t.date_enc)
        edges=np.r_[0,cnt.cumsum()]
        def w(s):
            return ev.compare_matrix(y,s,edges)
        a,b,c,e,g=map(w,[v,p,q,f,r])
        np.testing.assert_allclose(c.diagonal(),g.diagonal())
        pos=np.add.reduceat(y.astype(float),edges[:-1])
        den=np.outer(pos,cnt-pos)
        np.testing.assert_allclose(pos/cnt,t.actual)
        for i,day in enumerate(days0):
            feature=(vx[sl[i]] if val else x[sl[day]]).astype(float)
            l,h=edges[i:i+2]
            labels=y[l:h]
            assert len(feature)==len(labels)
            sq=np.sort(q[l:h])
            tied=np.r_[False,sq[1:]==sq[:-1]]|np.r_[sq[1:]==sq[:-1],False]
            sr=np.sort(r[l:h])
            sv=np.sort(v[l:h])
            np.testing.assert_array_equal(sr[~tied],sv[~tied])
            for value in np.unique(sq[tied]):
                ix=np.flatnonzero(sq==value)
                np.testing.assert_allclose(sr[ix],np.interp(ix.mean(),np.arange(len(sv)),sv))
            np.testing.assert_allclose(np.mean(q[l:h]),t.mu.iloc[i],atol=1e-9)
            # Intercept need not be found, as only within-day ranks are evaluated.
            pred=feature@coef.T@basis(t.mu.iloc[i])
            np.testing.assert_allclose(roc_auc_score(labels,pred),b[i,i]/den[i,i],atol=1e-6)
            sub=[]
            for rep in range(6):
                rng=np.random.default_rng(601217+10*day+rep)
                one,two=np.array_split(rng.permutation(len(labels)),2)
                for target,other in [(one,two),(two,one)]:
                    outcome=labels[target]
                    if len(np.unique(outcome))<2:
                        continue
                    seen=labels[other].mean()
                    score=feature[target]@coef.T@basis(seen)
                    sub.append([roc_auc_score(outcome,s) for s in
                                (v[l:h][target],p[l:h][target],q[l:h][target],score)])
            a0,p0,q0,seen0=np.mean(sub,axis=0)
            days.append(dict(period=tag,date_enc=day,actual=t.actual[i],mu=t.mu[i],
                V21=a[i,i]/den[i,i],point=b[i,i]/den[i,i],integral=c[i,i]/den[i,i],
                tie_count=tied.sum(),max_tie_change=np.max(abs(sr-sv)),half_V21=a0,half_point=p0,half_integral=q0,half_other_outcome=seen0,
                split_gain=seen0-p0,covered=t.variable_coverage[i],
                stock_loss_delta=t.integral_loss[i]-t.point_loss[i]))
        rng=np.random.default_rng(6060+start)
        ix=(rng.integers(len(t),size=(2500,len(t)//5,1))+np.arange(5))%len(t)
        ix=ix.reshape(len(ix),len(t))
        group=pd.DataFrame(days[-len(t):])
        mask=np.zeros((len(ix),len(t)))
        np.add.at(mask,(np.arange(len(ix))[:,None],ix),1)
        daily=(group.integral-group.point).to_numpy()
        intervals.append(pd.DataFrame(dict(period=tag,
            pooled=ev.quadratic(mask,c-b)/ev.quadratic(mask,den),
            daily=daily[ix].mean(1),loss=group.stock_loss_delta.to_numpy()[ix].mean(1),
            fixed_daily=((c-e).diagonal()/den.diagonal())[ix].mean(1),
            split_gain=group.split_gain.to_numpy()[ix].mean(1))))
    t=pd.DataFrame(days)
    write(t,'attribution_days')
    t["period"]=np.where(t.period=="validation","validation","train_oof")
    group=t.groupby(["period","covered"]).agg(days=("date_enc","size"),
        V21=("V21","mean"),point=("point","mean"),integral=("integral","mean"),
        split_gain=("split_gain","mean")).reset_index()
    write(group,"coverage")
    print(group.round(5).to_string(index=False))
    comp=t.groupby("period").mean().reset_index()
    write(comp,"attribution")
    print(comp.round(6).to_string(index=False))
    out=[]
    for name,arr in [('train_oof',intervals[:3]),('validation',intervals[3:])]:
        for field in intervals[0].columns[1:]:
            r=np.mean([s[field].to_numpy() for s in arr],axis=0)
            lo,hi=np.quantile(r,[.025,.975])
            out.append(dict(period=name,metric=field,low=lo,high=hi))
    write(out,'intervals')
    print(pd.DataFrame(out).round(7).to_string(index=False))

if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()

