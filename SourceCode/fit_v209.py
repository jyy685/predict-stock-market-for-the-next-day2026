"""Train only on the historical prefix. Predictions are local history only."""
import sys,time
from dictionary_v208 import C,KEY,LAGS,FEATURES,Path,np,pd,own,threadpool_limits
sys.path.insert(0,str(C/'lib'))
from catboost import CatBoostRegressor
D=Path('Results/V209')
def data():
    f=pd.read_parquet(C/'features.parquet')
    src=pd.concat([pd.read_parquet(k+'.parquet',columns=KEY+['label']) for k in ['Train','Validation']]).sort_values(KEY[:2]).reset_index(drop=True)
    assert f[KEY].equals(src[KEY])
    X=f.drop(columns=KEY).astype('float32')
    assert X.shape==(874839,84)
    return src,X
def clean(X):
    keys=KEY+LAGS+FEATURES
    x=pd.concat([pd.read_parquet(k+'.parquet',columns=keys) for k in ['Train','Validation']]).sort_values(KEY[:2])
    vals=pd.concat([pd.DataFrame(own(g,True)[0]) for _,g in x.groupby('date_enc')],ignore_index=True)
    np.testing.assert_array_equal(X.iloc[:,:22].values,vals.iloc[:,:22].values.astype('float32'))
    return vals.astype('float32')
def fit(x,y,expert=False,seed=711):
    model=CatBoostRegressor(iterations=70 if expert else 100,depth=4 if expert else 5,learning_rate=.06,l2_leaf_reg=50,random_seed=seed,
        loss_function='RMSE',verbose=False,allow_writing_files=False,thread_count=6)
    model.fit(x,y)
    return model
def run(variants,origins):
    src,X=data()
    d=src.date_enc.to_numpy()
    features=dict(own=X.iloc[:,:42],all=X,fast=X.iloc[:,list(range(11))+list(range(22,42))])
    if 'clean' in variants:features['clean']=clean(X)
    a=src[src.date_enc<250]
    p=a.groupby('date_enc').label.transform('mean').to_numpy()
    y=(a.label.values-p)/np.maximum(.1,p*(1-p))
    for k in origins:
        j=np.searchsorted(d,k-1);l=np.searchsorted(d,k)
        assert d[j-1]==k-2 and k<=250 and j<len(y)
        for v in variants:
            start=time.perf_counter()
            dest=C/('%s_%s.npz'%(v,k))
            x=features[v]
            model=fit(x.iloc[:j],y[:j])
            z=model.predict(x.iloc[l:],thread_count=6)
            assert np.isfinite(z).all() and np.ptp(z)>0
            np.savez_compressed(dest,pred=z,day=d[l:],importance=model.feature_importances_,cols=np.array(x.columns.tolist(),str))
            print(k,v,len(z),round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):
        run(sys.argv[1].split(','),list(map(int,sys.argv[2:])))
