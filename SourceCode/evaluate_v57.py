"""V57 forward evaluation of frozen graph statistics with historical V21 scores."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from gls_v57 import OUT, SEED, REPS
from pair_market_v24 import aligned
from market_evaluation import block_metrics, quadratic


def CI(diff):
    lo,hi = np.quantile(diff,[.025,.975])
    return {'lo':lo,'hi':hi}


def bootstrap(n,rng):
    starts = rng.integers(n,size=(2500,n//5))
    idx = ((starts[:,:,None]+np.arange(5))%n).reshape(len(starts),n)
    m = np.zeros((len(idx),n))
    np.add.at(m,(np.arange(len(idx))[:,None],idx),1)
    return m


def main():
    frame = pd.read_csv(OUT/'daily.csv')
    rng = np.random.default_rng(SEED+250)
    np.testing.assert_array_equal(frame.date_enc,np.arange(250))
    print(frame[['ess','n','negative','gap_0']].describe())
    m = bootstrap(len(frame),rng)
    stats = []
    for name in ['equal','ind','group','perm','full']:
        x = frame['mse_'+name].to_numpy()
        delta = frame.mse_full.to_numpy()-x
        stats.append(dict(model=name,mse=x.mean(),rmse=np.sqrt(x.mean()),delta_full_minus_ref=delta.mean(),
                          **CI(m@delta/len(x)),days_full_better=(delta<0).sum()))
    print(pd.DataFrame(stats).to_string(index=False))
    pd.DataFrame(stats).to_csv(OUT/'mechanism.csv',index=False)
    panel = pd.read_parquet('Train.parquet',columns=['sample_id','date_enc','Stk_enc','label'],
                            use_threads=False).sort_values(['date_enc','Stk_enc']).reset_index(drop=True)
    assert panel.sample_id.is_unique and panel.label.isin([0,1]).all()
    y = panel.groupby('date_enc').label.mean().to_numpy()
    x = np.column_stack([np.ones(len(frame)),frame[['breadth','week','ind_gap','group_gap']]])
    g = frame[[f'gap_{j}' for j in range(REPS+1)]].to_numpy()
    results,boot,details = [],[],[]
    for start in [100,150,200]:
        train = np.arange(start-1)
        test = np.arange(start,start+50)
        pinv = np.linalg.pinv(x[train])
        z = g-x@(pinv@g[train])
        z /= z[train].std(axis=0).clip(1e-10)
        resid = y-x@(pinv@y[train])
        beta = (z[train].T@resid[train])/(2*len(train))
        dx = np.clip(.2*z[test]*beta/y[train].std(),-.12,.12)
        assert np.isfinite(dx).all()
        d,label,base = aligned(str(start),start,start,start+49,panel)
        res,w0,den,_,_ = block_metrics(label,d,base)
        far = abs(test[:,None]-test[None,:])>=12
        m = bootstrap(len(test),rng)
        for k in range(-1,REPS+1):
            score = base if k<0 else base+dx[d-start,k]
            cur,w,_,_,_ = block_metrics(label,d,score)
            np.testing.assert_allclose(w.diagonal(),w0.diagonal())
            if k==0:
                boot.append(quadratic(m,w-w0)/quadratic(m,den))
                details.extend(dict(date_enc=t,rate=y[t],resid=resid[t],z=z[t,0],beta=beta[0],shift=dx[j,0])
                               for j,t in enumerate(test))
            results.append(dict(start=start,shuffle=k,pooled=cur['pooled'],sparse12=cur['sparse12'],
                                daily=cur['daily'],far12=w[far].sum()/den[far].sum(),
                                delta=cur['pooled']-res['pooled'],delta12=cur['sparse12']-res['sparse12'],
                                delta_far=(w-w0)[far].sum()/den[far].sum(),
                                beta=beta[k] if k>=0 else 0,
                                rho=np.corrcoef(z[test,k],resid[test])[0,1] if k>=0 else 0))
    table = pd.DataFrame(results)
    table.to_csv(OUT/'folds.csv',index=False)
    pd.DataFrame(details).to_csv(OUT/'predictions.csv',index=False)
    print(table[table.shuffle<=0].to_string(index=False))
    means = table.drop(columns=['start']).groupby('shuffle').mean()
    means.to_csv(OUT/'summary.csv')
    print(means.head(2).to_string())
    info = dict(**CI(np.mean(boot,axis=0)),wins=int((means.loc[0,'delta']>means.loc[1:,'delta']).sum()),
                positive_folds=int((table.loc[table.shuffle==0,'delta']>0).sum()))
    print(info)
    pd.DataFrame([info]).to_csv(OUT/'checks.csv',index=False)
    np.testing.assert_allclose(means.loc[-1,['pooled','daily','sparse12']],[.560383,.537555,.588390],atol=1e-6)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
