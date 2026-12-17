"""Post hoc: whether negative weights explain the contemporaneous failure."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from gls_v57 import OUT, SEED, FIELDS, build, weights
from evaluate_v57 import bootstrap, CI


def main():
    train = pq.ParquetFile('Train.parquet')
    rel = pq.ParquetFile('Relation.parquet',read_dictionary=['relation'])
    results = []
    for t in range(250):
        day = train.read_row_group(t,columns=FIELDS,use_threads=False).to_pandas().sort_values('Stk_enc')
        assert day.date_enc.iloc[0]==t
        sector,cell,mats = build(day,rel.read_row_group(t,use_threads=False))
        x = day.up_lag0.to_numpy(float)
        rng = np.random.default_rng(SEED+t)
        folds = rng.permutation(sector.max()+1)[sector]%5
        errors = []
        for f in range(5):
            src = np.flatnonzero((x>=0)&(folds!=f))
            dst = np.flatnonzero((x>=0)&(folds==f))
            w = weights(src,sector,cell,mats,rng)
            positive = np.maximum(w[3:],0)
            positive /= positive.sum(axis=1)[:,None]
            errors.append(np.vstack([w[:4],positive])@x[src]-x[dst].mean())
        mse = np.mean(np.square(errors),axis=0)
        results.append([mse[0],mse[1],mse[3],mse[4],mse[5:].mean()])
    x = pd.DataFrame(results,columns=['equal','ind','full','positive','positive_perm'])
    old = pd.read_csv(OUT/'daily.csv')
    np.testing.assert_allclose(x[['equal','ind','full']],old[['mse_equal','mse_ind','mse_full']],atol=1e-12)
    m = bootstrap(len(x),np.random.default_rng(SEED+250))
    rows = []
    for col in x:
        for ref in ['ind','positive']:
            delta = (x[col]-x[ref]).to_numpy()
            rows.append(dict(model=col,ref=ref,rmse=np.sqrt(x[col].mean()),mse_diff=delta.mean(),
                             **CI(m@delta/len(x))))
    print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(rows).to_csv(OUT/'clip.csv',index=False)
    x.to_csv(OUT/'clip_daily.csv',index_label='date_enc')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
