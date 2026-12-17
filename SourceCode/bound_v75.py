"""Check the usable upper envelope without fitting any label."""
import pandas as pd
import numpy as np
from cycle_v75 import load,OUT

def run():
    a=pd.read_csv(OUT/'inputs.csv',index_col=0)
    x=load()
    rows=[]
    for d,g in x.groupby("date_enc"):
        m=g.feature012-g.feature012.min()
        keep=(m>=.02)&(g.turn>=200)&(g.liq>=40)&(g.v_ret!=0)
        ratio=g.v_ret.abs()*1e6/(g.turn+30)/(m+.004)/g.liq.clip(lower=1)
        rows.append(dict(date_enc=d,n=keep.sum(),upper999=ratio[keep].quantile(.999),peak=ratio[keep].max()))
    q=pd.DataFrame(rows).set_index('date_enc').join(a[['elapsed','upper']])
    q['upper99']=np.exp(q.pop('upper'))
    q.to_csv(OUT/'bound.csv')
    print(q.groupby('elapsed').median().round(2))
    print(q.corr(method='spearman').round(4))
    print((q.peak>q.elapsed).sum())

if __name__=='__main__':
    run()
