"""V58. Date order vs the exchangeable baseline. Only Train is used."""
from pathlib import Path
from itertools import permutations
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

OUT = Path('Results/V58')
LAGS = ['up_lag%d'%i for i in range(4,-1,-1)]
PATHS = [p for p in permutations(range(5)) if p[0] < p[-1]]
START = (100,150,200)
METRICS = ['gap_mse','daily_auc','market_mse','market_auc','full_auc']


def read():
    frame = pd.read_parquet('Train.parquet',columns=['date_enc','label']+LAGS,use_threads=False)
    assert frame.label.isin([0,1]).all() and frame[LAGS].isin([-1,0,1]).all().all()
    rows, orders, pos, neg = [],[],[],[]
    for day,g in frame.groupby('date_enc'):
        z = g[LAGS].to_numpy(float)
        a = z[(z>=0).all(axis=1)]
        c = np.corrcoef(a.T)
        e = c[np.triu_indices(5,1)].mean()
        paths = np.array([np.mean([c[i,j] for i,j in zip(p,p[1:])]) for p in PATHS])
        np.testing.assert_allclose(paths.mean(),e,atol=1e-12)
        orders.append(paths-e)
        b = np.nanmean(np.where(z<0,np.nan,z),axis=0)
        y = g.label.to_numpy(float)
        cls = z[:,-1].astype(int)+1
        n = np.bincount(cls,minlength=3)
        w = np.bincount(cls,weights=y,minlength=3)
        gap = w[2]/n[2]-w[1]/n[1]
        pos.append(w)
        neg.append(n-w)
        rows.append(dict(day=day,n=len(a),today=b[-1],week=b.mean(),adj=paths[0],exchange=e,
                         order=paths[0]-e,rate=y.mean(),gap=gap))
    d = pd.DataFrame(rows)
    np.testing.assert_array_equal(d.day,np.arange(250))
    return d, np.stack(orders), np.stack(pos), np.stack(neg)


def ridge(x,y,n,start):
    if x.shape[1]==0:
        return np.full(50,y[:n].mean())
    z = (x-x[:n].mean(0))/x[:n].std(0)
    beta = np.linalg.solve(z[:n].T@z[:n]+np.eye(x.shape[1])*n,z[:n].T@(y[:n]-y[:n].mean()))
    return y[:n].mean()+z[start:start+50]@beta


def wins(s,p,q):
    scores = s.ravel()
    w = .5*(1+np.sign(scores[:,None]-scores[None,:]))*p.ravel()[:,None]*q.ravel()[None,:]
    return w.reshape(50,3,50,3).sum((1,3))


def evaluate(d,p,q,x,start):
    j = slice(start,start+50)
    today = d.today.to_numpy()-.5
    m = np.column_stack([today,d.week-.5,x,x*today[:,None]])
    r = ridge(m,d.rate.to_numpy(),start-1,start)
    gap = ridge(x,d.gap.to_numpy(),start-1,start)
    score = r[:,None]+gap[:,None]*np.column_stack([np.zeros(50),-.5-today[j],.5-today[j]])
    market = np.broadcast_to(r[:,None],score.shape)
    p,q = p[j],q[j]
    full, only = wins(score,p,q),wins(market,p,q)
    den = np.outer(p.sum(1),q.sum(1))
    daily = full.diagonal()/den.diagonal()
    check = roc_auc_score(np.tile([0,1],p.size),np.repeat(score.ravel(),2),
                          sample_weight=np.column_stack([q.ravel(),p.ravel()]).ravel())
    np.testing.assert_allclose(check,full.sum()/den.sum())
    a = np.stack([(gap-d.gap.to_numpy()[j])**2,daily,(r-d.rate.to_numpy()[j])**2],1)
    return a,only,full,den,gap,r


def metrics(pred,counts):
    a,only,full,den,_,_ = pred
    f = lambda w: ((counts@w)*counts).sum(1)
    return np.column_stack([counts@a/50,f(only)/f(den),f(full)/f(den)])


def run():
    d,delta,p,q = read()
    models = dict(base=np.empty((250,0)),A=d[['adj']].values,E=d[['exchange']].values)
    for i,path in enumerate(PATHS):
        models[''.join(map(str,path))] = np.column_stack([d.exchange,delta[:,i]])
    folds, predictions, draws = [],[],[]
    rng = np.random.default_rng(20261216)
    for start in START:
        keep = {}
        for k,x in models.items():
            out = evaluate(d,p,q,x,start)
            result = metrics(out,np.ones((1,50)))[0]
            folds.append(dict(model=k,first=start,**dict(zip(METRICS,result))))
            if k in ('base','A','E','01234'):
                keep[k] = out
                predictions.append(pd.DataFrame(dict(model=k,day=np.arange(start,start+50),
                                              gap_pred=out[4],rate_pred=out[5],daily_auc=out[0][:,1])))
        for length in (5,10):
            idx = (rng.integers(50,size=(2000,50//length,1))+np.arange(length)).reshape(2000,50)%50
            counts = np.zeros((2000,50))
            np.add.at(counts,(np.arange(2000)[:,None],idx),1)
            diff = metrics(keep['01234'],counts)-metrics(keep['E'],counts)
            draws.append(pd.DataFrame(diff,columns=METRICS).assign(block=length,draw=np.arange(len(diff))))
    folds = pd.DataFrame(folds)
    summary = folds.groupby('model',sort=False)[METRICS].mean().reset_index()
    interval = pd.concat(draws).groupby(['block','draw'])[METRICS].mean().groupby('block').quantile([.025,.975])
    for name,table in [('observed',d),('folds',folds),('summary',summary),
                       ('predictions',pd.concat(predictions)),('paired',interval.reset_index())]:
        table.to_csv(OUT/(name+'.csv'),index=False)
    print(folds[folds.model.isin(['base','A','E','01234'])].to_string(index=False))
    print(summary.head(4).to_string(index=False))
    print(interval)
    for group in [summary.iloc[3:],summary[summary.model.str.endswith('4')]]:
        print('True path ranks of',len(group))
        print(group[METRICS].mul([1,-1,1,-1,-1]).rank().iloc[0])
    print(d.describe().T)
    print(d[['adj','exchange','order','rate','gap']].corr())


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
