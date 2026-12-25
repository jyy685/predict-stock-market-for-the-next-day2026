import sys,time
from fit_v209 import C,data,fit,np,pd,threadpool_limits
def run(keys):
    src,X=data();d=src.date_enc.to_numpy()
    a=src[d<250];p=a.groupby('date_enc').label.transform('mean').values
    y=(a.label.values-p)/np.maximum(.1,p*(1-p))
    for k in keys:
        l=np.searchsorted(d,k);j=np.searchsorted(d,k-1)
        assert d[j-1]==k-2 and k<=250
        for key,x in [('own',X.iloc[:,:42]),('all',X)]:
            z={}
            for side,mask in [('bull',p[:j]>.5),('bear',p[:j]<=.5)]:
                xx=x.iloc[:j].iloc[mask]
                model=fit(xx,y[:j][mask],True)
                z[side]=model.predict(x.iloc[l:],thread_count=6)
                assert np.isfinite(z[side]).all()
            np.savez_compressed(C/('experts_'+key+'_'+str(k)+'.npz'),day=d[l:],**z)
            print(k,key,flush=True)
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):run(list(map(int,sys.argv[1:])))
