"""Freeze two families on Train, then run paired, historical-only evaluation."""
from imbalance_v165 import D,E,make,read,labels,auc,far,threadpool_limits,np,pd
from check_v157 import assess
from sklearn.metrics import roc_auc_score
def selected(root):
    f=pd.concat([read(root/(split+'_features.csv')) for split in ('Train','Validation')])
    z=read(root/'lock.csv')
    assert f.index.tolist()==list(range(275)) and z.index.is_unique
    return f[z.index]*z.sign
def review(root):
    x=selected(root)
    def builder(tag,days,origin,p,n):
        assert min(days)>=50
        return x.loc[days]
    z=assess(builder,root)
    z['drop_best']=(z[['d100','d150','d200']].sum(1)-z[['d100','d150','d200']].max(1))/2
    z['eligible']=z.pass_all & (z.drop_best>0)&(z.gap_cross>=0)
    y=pd.concat([labels(k) for k in ('Train','Validation')])
    b=y['sum']/y['size']
    obs=pd.concat([read('Results/V'+str(i)+'/dates.csv') for i in (108,115)]).b
    r=[]
    for a,e in [(0,48),(50,99),(100,149),(150,199),(200,249),(250,274),(50,249)]:
        ix=np.arange(a,e+1)
        for k in x:
            u=x.loc[ix,k];v=b.loc[ix]
            def direction(mask):
                h=v[mask]>.5
                return roc_auc_score(h,u[mask]) if h.nunique()==2 else np.nan
            ext=(v<=.2)|(v>=.8)
            mixed=obs.loc[ix].between(.2,.8)
            r.append(dict(key=k,start=a,end=e,mean=u.mean(),sd=u.std(),today=u.corr(obs.loc[ix]),imbalance=u.corr(abs(obs.loc[ix]-.5)),
                       tomorrow=u.corr(v),auc_dir=direction(v>=0),extreme_dir=direction(ext),extreme_n=sum(ext),
                       mixed_dir=direction(mixed),from_mixed_extreme=direction(ext&mixed),mixed_extreme_n=sum(ext&mixed)))
    pd.DataFrame(r).to_csv(root/'direction.csv',index=False)
    z.to_csv(root/'review.csv')
    raw=pd.read_parquet('Validation.parquet',columns=['date_enc','label'])
    for k in x:
        assert abs(z.loc[k,'validation']-roc_auc_score(raw.label,raw.date_enc.map(x[k])))<1.e-12
    print(z.nlargest(6,'mean3')[['mean3','validation','delta_whole','gap_cross','above','d18','win18','drop_best']].round(4).to_string())
    print('qualified',z.eligible.sum(),flush=True)
if __name__=='__main__':
    with threadpool_limits(1):
        make('Validation')
        for root in [D,E]:review(root)

