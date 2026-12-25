"""Rebuild all group descriptors from one raw date, replay historical folds."""
from groups_v231 import snapshot,pq,threadpool_limits,Path,np,pd
from features_v14 import snapshot as price_features
from price_v14 import INPUTS
from score_day_v216 import market_stats,rank01,score_day
from replay_v227 import dispersion
from ranks_v209 import inputs,pred,TAGS,roc_auc_score
from scipy.special import expit
D=Path("Results/V234")
KEYS=['X','H','A','C','rho','spread','degree','wave','lag','cross']
def describe(g,rel):
    assert 'label' not in g and g.date_enc.nunique()==1
    g=g[INPUTS].reset_index(drop=True)
    q,_=price_features(g)
    np.testing.assert_array_equal(g.sample_id,q.sample_id)
    for k in ['v_missing','v_bounce','v_pullback','v_range','v_ret','v_gap']:g[k]=q[k].values
    vals,_=snapshot(g,rel)
    def gap(a,b,j):return vals['25'+a+str(j)]-vals['25'+b+str(j)]
    m=np.array([gap('S','O',j) for j in range(5)])
    wave=(m[0]**2-np.mean(m[1:]**2))*np.sign(gap('S','O','_loc'))
    lag=gap('A','O',2)-gap('A','O',1)
    cross=m[0]-vals['25S_open']+vals['25O_open']
    c,t,u=g.feature013.values,g.feature011.values,g.up_lag0.values
    rho=abs(np.corrcoef(rank01(c),rank01(t))[0,1])
    z=np.array([*market_stats(c,t),rho,dispersion(c,t,u),vals['degree'],wave,lag,cross])
    assert np.isfinite(z).all()
    return z
def daily(g,u,z,h):
    assert h.shape[1]==len(KEYS) and 49<=len(h)<=249 and len(g)==len(u)
    n=len(g)
    raw=score_day(g.feature013,g.feature011,u,h[:49,:4])
    x0=np.median(h[:49,0])
    rho,deg,wave,lag,cross=np.sign(z[[4,6,7,8,9]]-h[:49,[4,6,7,8,9]]).sum(0)/50
    alpha=1-(1+rho)/4
    log=h[:,5]
    v=(log-log.mean())/log.std()
    bias=(v@(h[:,0]-h[:,0].mean()))/(v@v+len(v)/10)
    shift=np.clip((z[5]-log.mean())/log.std(),v.min(),v.max())*bias
    width=.5/np.sqrt(n-1)
    zero=raw-z[0]+alpha*(z[0]-x0)+width*deg
    half=zero-.5*alpha*shift
    return {'wave':half+width*wave,'V230':half,'zero_trio':zero+width*(wave+lag+cross)/3}
def run():
    rel=pq.ParquetFile('Relation.parquet',read_dictionary=['relation'])
    a=pd.concat([pd.read_parquet(split+'.parquet',columns=INPUTS) for split in ['Train','Validation']]).sort_values(['date_enc','Stk_enc'])
    groups=dict(list(a.groupby('date_enc')))
    assert list(groups)==list(range(275))
    z=np.array([describe(g,rel) for d,g in groups.items()])
    pd.DataFrame(z[:249],columns=KEYS).to_csv(D/'history.csv',index=False,float_format='%.17g')
    np.testing.assert_array_equal(pd.read_csv(D/'history.csv',float_precision='round_trip').values,z[:249])
    data=inputs()
    cal=pd.read_csv("Results/V233/mapping.csv",index_col=0,float_precision='round_trip')
    ref=pd.read_csv('Results/V233/windows.csv',index_col=0)
    check=pd.read_csv('Results/V233/daily.csv').set_index(['name','day'])
    rows=[];rng=np.random.default_rng(234)
    for tag in TAGS:
        d,y,_,_,_,m,_=pred(*data[:4],tag)
        with np.load('outputs/v21/'+tag+'.npz') as f:v=f['V19'][np.isin(f['date'],d)]
        u=v-pd.Series(v).groupby(d).transform('mean').values+m
        prefix=99 if tag=='frozen' else d.min()-1
        buf={}
        for day in np.unique(d):
            g=groups[day];p=u[d==day]
            scores=daily(g,p,z[day],z[:prefix])
            if tag=='validation':
                j=rng.permutation(len(g));alt=g.iloc[j]
                again=daily(alt,p[j],describe(alt,rel),z[:prefix])
            for k,r in scores.items():
                prob=expit(cal.at[k,'intercept']+cal.at[k,'slope']*r)
                buf.setdefault(k,[]).append(prob)
                if tag=='validation':
                    np.testing.assert_allclose(again[k],r[j],rtol=0,atol=1.e-11)
                    np.testing.assert_allclose(prob.mean(),check.at[(k,day),'prob'],atol=1.e-11,rtol=0)
        for k,p in buf.items():
            auc=roc_auc_score(y,np.concatenate(p));err=auc-ref.at[k,tag]
            assert abs(err)<1.e-11,(k,tag,err)
            rows.append(dict(name=k,tag=tag,n=len(y),auc=auc,error=err))
        print(tag,flush=True)
    t=pd.DataFrame(rows);t.to_csv(D/'replay.csv',index=False)
    print('checked',len(t),'max error',t.error.abs().max())
if __name__=='__main__':
    with threadpool_limits(1):run()
