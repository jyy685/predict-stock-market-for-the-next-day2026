from score_day_v216 import score_day,market_stats
from ranks_v209 import inputs,TAGS,pred,Path,pd,np,roc_auc_score,threadpool_limits
D=Path('Results/V219')
def run():
    data=inputs();a=data[0]
    hist=np.array([market_stats(g.feature013,g.feature011) for _,g in a[a.date_enc<49].groupby('date_enc')])
    pd.DataFrame(hist,columns=['X','H','A','continuous_A']).to_csv(D/'reference.csv',index=False,float_format='%.17g')
    x=pd.read_csv(D/'reference.csv',float_precision='round_trip').values
    np.testing.assert_array_equal(x,hist)
    refs=pd.read_csv('Results/V218/audit.csv')
    out=[];rng=np.random.default_rng(219)
    for tag in TAGS:
        d,y,_,_,_,m,_=pred(*data[:4],tag)
        z=a[a.date_enc.isin(d)]
        with np.load('outputs/v21/'+tag+'.npz') as f:v=f['V19'][np.isin(f['date'],d)]
        # V122 adds a constant to V19 on each date. Restore from the pre-calibration mean.
        u=v-pd.Series(v).groupby(d).transform('mean').values+m
        buf={}
        for day,g in z.groupby('date_enc'):
            c,t=g.feature013.values,g.feature011.values
            s=u[d==day]
            for key,h,norm in [('original',x,False),('first',x[:24],False),('last',x[24:],False),('normal',x,True)]:
                for method in ['V205','smooth_X','weaker_X']:
                    p=score_day(c,t,s,h,method,norm)
                    if key=='original' and method=='smooth_X':
                        j=rng.permutation(len(s))
                        np.testing.assert_allclose(p[j],score_day(c[j],t[j],s[j],h),rtol=0,atol=1e-12)
                    buf.setdefault((key,method),[]).append(p)
        for (key,name),v0 in buf.items():
            auc=roc_auc_score(y,np.concatenate(v0))
            if key=='original':
                target=refs[refs.tag==tag]
                value=target.V205.iloc[0] if name=='V205' else target[target.name==name].auc.iloc[0]
                assert abs(auc-value)<1e-11,(tag,name,value,auc)
            out.append(dict(tag=tag,history=key,method=name,auc=auc))
        print(tag,flush=True)
    v=pd.DataFrame(out).pivot(index=['history','tag'],columns='method',values='auc')
    v['diff']=v.smooth_X-v.V205;v['ctrl']=v.weaker_X-v.V205
    v.to_csv(D/'replay.csv')
    print(v.groupby(level=0).agg({'diff':['mean','min',lambda a:(a>0).sum()],'ctrl':['mean','min',lambda a:(a>0).sum()]}))
if __name__=='__main__':
    with threadpool_limits(1):run()
