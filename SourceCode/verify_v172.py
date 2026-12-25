"""Held-fixed date adjustment. Historical validation only."""
import audit_v168 as a
import conditional_v171 as c
from adjust_v167 import *
ROOT=Path('Results/V172')
def calc(f,o,days):
    x=f.iloc[:,4:].to_numpy()
    h=history().b-.5
    z=np.stack([np.ones(len(h)),abs(h),h],axis=1)
    tr=np.arange(o-1)
    u=x-z@np.linalg.lstsq(z[tr],x[tr],rcond=None)[0]
    v=np.column_stack([pct(k[tr],k[days]) for k in u.T])*.15
    v[~history().b.loc[days].between(.2,.8).to_numpy()]=0
    out=pd.DataFrame(dict(full=v.mean(1),reverse=-v.mean(1)),index=days)
    for i,k in enumerate(f.columns[4:]):out['without_'+k]=np.delete(v,i,axis=1).mean(1)
    np.testing.assert_allclose(out.full,c.conditional(f,o,days)['mirror.mixed'],atol=1.e-14,rtol=0)
    return out
if __name__=='__main__':
    with threadpool_limits(1):
        a.ROOT=ROOT
        a.ablate=calc
        a.panel=c.factors
        a.permutation()
        x=read(ROOT/'omission.csv').loc['full']
        v=read('Results/V171/folds.csv').loc['mirror.mixed']
        np.testing.assert_allclose(x.iloc[:-1].to_numpy(float),v.iloc[:-1].to_numpy(float),atol=1.e-12,rtol=0)

