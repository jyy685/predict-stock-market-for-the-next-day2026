"""Exploratory supervised prediction of liquidity cycle progress."""
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from cycle_v75 import OUT,metrics,SEED

def run():
    a=pd.read_csv(OUT/'inputs.csv',index_col=0)
    t=pd.read_parquet('Train.parquet',columns=['date_enc','label']).groupby('date_enc').label.agg(['sum','size'])
    e=a.elapsed.to_numpy()
    z=a[['relative','width','upper','flat_gap','side']].to_numpy()
    rows,days=[],[]
    for start in [100,150,200,75,125,175,0]:
        k=start-1 if start else 99
        q=np.arange(start,start+50) if start else np.arange(150,250)
        cases={'width':z[q,1]}
        # Same random seed and model parameters for all targets.
        for i in range(20):
            label=np.r_[np.arange(21-i,21),e[:k-i]]
            fit=ExtraTreesRegressor(n_estimators=128,max_depth=4,min_samples_leaf=4,n_jobs=1,random_state=SEED)
            cases['cycle' if i==0 else 'fake'+str(i)]=fit.fit(z[:k],label).predict(z[q])
        for name,s in cases.items():
            rows.append(dict(start=start,name=name,rho=spearmanr(s,e[q]).statistic,
                        **metrics(s,t['sum'].to_numpy()[q],t['size'].to_numpy()[q])))
            if not name.startswith('fake'):
                days.extend(dict(start=start,name=name,date_enc=d,score=v) for d,v in zip(q,s))
    y=pd.DataFrame(rows)
    y.to_csv(OUT/'cycle_folds.csv',index=False)
    pd.DataFrame(days).to_csv(OUT/'cycle_daily.csv',index=False)
    print(y[~y.name.str.startswith('fake')].round(6).to_string(index=False))
    print(y[y.start.isin([100,150,200])].groupby('name').mean().sort_values('auc',ascending=False).round(6))

if __name__=='__main__':
    run()
