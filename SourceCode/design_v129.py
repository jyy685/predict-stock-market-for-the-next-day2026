"""Date designs on anonymous *hypothetical* consecutive days only."""
from pathlib import Path
from math import comb
import numpy as np
import pandas as pd
from numba import njit
OUT=Path("Results/V129")
def partition(w,k,g=12):
    w=np.asarray(w,float)
    if w.ndim!=1 or not np.isfinite(w).all() or np.any(w<=0) or len(w)<1+g*(k-1):
        raise ValueError('invalid pool or weights')
    a=np.zeros((len(w)+g,k+1))
    a[:,0]=1.
    for i in range(len(w)-1,-1,-1):
        a[i,1:]=a[i+1,1:]+w[i]*a[i+g,:-1]
    return a
def draw(w,k,n,seed,g=12):
    w=np.asarray(w,float)
    a=partition(w,k,g)
    rng=np.random.default_rng(seed)
    out=np.full((n,k),-1,int)
    i=np.zeros(n,int)
    left=np.full(n,k,int)
    for day in range(len(w)):
        rows=np.flatnonzero((left>0)&(i<=day))
        l=left[rows]
        q=w[day]*a[day+g,l-1]/a[day,l]
        hit=rows[rng.random(len(rows))<q]
        out[hit,k-left[hit]]=day
        left[hit]-=1
        i[hit]=day+g
    assert (left==0).all() and (np.diff(out,axis=1)>=g).all()
    return out

@njit
def greedy(length,trials,seed):
    np.random.seed(seed)
    count=np.empty(trials,np.int32)
    for i in range(trials):
        ok=np.ones(length,np.bool_)
        n=0
        for j in np.random.permutation(length):
            if ok[j]:
                n+=1
                ok[max(0,j-11):j+12]=False
        count[i]=n
    return count

def run():
    rec=[]
    for L in [205,210,225,250,275,300,365]:
        k=18
        ways=comb(L-11*17,k)
        w=np.ones(L)
        assert np.isclose(partition(w,k)[0,k],ways)
        m=greedy(L,50000,129+L)
        seq=np.random.default_rng(129+L).integers(12,16,(50000,17)).sum(1)
        s=draw(w,k,12000,L)
        gaps=np.diff(s,axis=1)
        rec.append(dict(pool=L,plans=str(ways),equal_step_plans=sum(L-17*j for j in range(12,(L-1)//17+1)),
            exact12_plans=L-204,p_all12=(L-204)/ways,expected_gap=12+(L-205)/19,
            p_gap12=18/(L-187),sim_gap12=(gaps==12).mean(),span=(1+gaps.sum(1)).mean(),
            greedy_mean=m.mean(),greedy_success=(m>=18).mean(),seq_success=(seq<L).mean()))
    f=pd.DataFrame(rec)
    f.to_csv(OUT/'geometry.csv',index=False)
    print(f.round(5).to_string(index=False))
if __name__=='__main__':run()

