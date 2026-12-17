"""State-dependent losses on archived out-of-fold market predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from retrieval_v65 import metrics
from uncertainty_v44 import ecdf
OUT=Path("Results/V68")
MODELS=["V5/tree","V54/direct","V52/cells_dispersion","V21/V21"]


def run():
    raw=pd.read_parquet("Train.parquet",columns=["date_enc","label"])
    target=raw.groupby("date_enc").label.agg(["sum","size","mean"])
    daily=pd.read_parquet("outputs/market_v5/daily.parquet",
         columns=["breadth","persistence",*[f"breadth{i}" for i in range(1,5)]],
         filters=[("date_enc",">=",100),("date_enc","<",250)]).sort_index()
    scores=pd.read_csv("Results/V61/daily.csv",index_col=0)[MODELS]
    np.testing.assert_array_equal(daily.index,scores.index)
    prior=daily[[f"breadth{i}" for i in range(1,5)]].mean(axis=1)
    state=2*(daily.persistence>0).astype(int)+((daily.breadth-.5)*(prior-.5)>0).astype(int)
    rows,states,days=[],[],[]
    for start in [150,175,200,225]:
        fit=np.arange(100,start-1)
        q=np.arange(start,start+25)
        # A pair must be in the same OOF forecast fold.
        ok=(fit[:,None]//50==fit[None,:]//50)&(abs(fit[:,None]-fit[None,:])>=12)
        assert (ok.sum(1)>0).all()
        x=scores.loc[fit].to_numpy()
        y=target.loc[fit,"mean"].to_numpy()
        pred=np.column_stack([ecdf(scores.loc[fit,k],scores.loc[q,k]) for k in MODELS])
        delta=(y[:,None]-y[None,:])[:,:,None]
        dist=x[:,None,:]-x[None,:,:]
        losses=((abs(delta)-delta*np.sign(dist))*.5*ok[:,:,None]).sum(1)/ok.sum(1)[:,None]
        pooled=losses.mean(0)
        def weights(s):
            count=np.bincount(s,minlength=4)
            tot=np.eye(4)[s].T@losses
            loss=(tot+20*pooled)/(count[:,None]+20)
            return count,loss,softmax(-loss/.05,axis=1)
        s=state.loc[fit].to_numpy()
        z=state.loc[q].to_numpy()
        count,loss,w=weights(s)
        for i in range(4):
            for j,key in enumerate(MODELS):
                states.append(dict(start=start,state=i,model=key,n=count[i],eval_n=(z==i).sum(),
                                   loss=loss[i,j],weight=w[i,j],fixed=softmax(-pooled/.05)[j]))
        forecasts=dict(equal=pred.mean(1),fixed=pred@softmax(-pooled/.05),
                       soft=(pred*w[z]).sum(1),hard=pred[np.arange(len(q)),loss[z].argmin(1)])
        for k in MODELS:
            forecasts[k]=scores.loc[q,k].to_numpy()
        rng=np.random.default_rng(start+681216)
        blocks=np.split(s,np.arange(5,len(s),5))
        for rep in range(199):
            _,_,fake=weights(np.concatenate([blocks[t] for t in rng.permutation(len(blocks))]))
            forecasts["null"+str(rep)]=(pred*fake[z]).sum(1)
        for name,value in forecasts.items():
            m=metrics(value,target.loc[q,"sum"].to_numpy(),target.loc[q,"size"].to_numpy())
            rows.append(dict(start=start,name=name,**m))
            if not name.startswith("null"):
                days.extend(dict(date_enc=d,state=c,name=name,score=r) for d,c,r in zip(q,z,value))
    res=pd.DataFrame(rows)
    res.to_csv(OUT/"folds.csv",index=False)
    pd.DataFrame(states).to_csv(OUT/"weights.csv",index=False)
    pd.DataFrame(days).to_csv(OUT/"daily.csv",index=False)
    t=res.pivot(index="name",columns="start",values="auc")
    t=t.join(res.groupby("name")[["auc","far","fixed12"]].mean())
    t["beats"]=(t.auc.to_numpy()[:,None]>t[t.index.str.startswith("null")].auc.to_numpy()).sum(1)
    t.to_csv(OUT/"summary.csv")
    print(t[~t.index.str.startswith("null")].round(6).to_string())


if __name__=="__main__":
    run()
