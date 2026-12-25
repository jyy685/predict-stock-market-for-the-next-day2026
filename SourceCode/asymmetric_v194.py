from confidence_v191 import D,Panel,confidence,pd,np,matrix,threadpool_limits,roc_auc_score,Path
import market_v121 as old
E=Path('Results/V194')
def prices(a):
    rows=[]
    for split in ['Train','Validation']:
        raw=pd.read_parquet(split+'.parquet',columns=['date_enc','Stk_enc','feature013','feature011','up_lag0','label'])
        for day,g in raw.groupby('date_enc'):
            c,t,u=g[['feature013','feature011','up_lag0']].to_numpy().T
            keep=(c!=0)&(t!=0)&(u>=0)
            v=c[keep];flat=c[keep&(u==0)].max()
            z=v[v!=flat]
            rows.append(dict(day=day,clean=np.unique(z).size/len(z),full=np.unique(v).size/len(v),distinct=np.unique(c).size/len(c)))
        y=raw.sort_values(['date_enc','Stk_enc'])
        for tag in ['100','150','200','offset_75','offset_125','offset_175','early','validation','frozen']:
            with np.load('outputs/v21/'+tag+'.npz') as f:
                d=f['date'];m=np.isin(d,y.date_enc);z=y[y.date_enc.isin(d)]
                np.testing.assert_array_equal(f['label'][m],z.label)
                np.testing.assert_array_equal(d[m],z.date_enc)
    v=pd.DataFrame(rows).set_index('day')
    np.testing.assert_allclose(1-v.distinct,a.discrete)
    return v
def aux(h,a,px):
    with np.load('outputs/v21/'+h.tag+'.npz') as f:
        mean=pd.Series(f['V19']).groupby(f['date']).mean().loc[h.d]
    hist=old.history()
    end=98 if h.tag=='frozen' else h.d.min()-2
    obs=hist.loc[h.d];s=old.signals(hist.loc[:end],obs)
    q=mean+s.sync*((obs.b<.2)|(obs.b>.8))
    out={'mean19':np.tanh(mean.to_numpy()),'mean122':np.tanh(q.to_numpy())}
    for col in px:
        v=px[col].iloc[:49].to_numpy()
        out[col]=(np.searchsorted(np.sort(v),px[col].loc[h.d])+.5)/25-1
    return out
def generate(h,a,px):
    g=confidence(a).loc[h.d]
    for name in ['joint','wing','split']:
        w=3.5-3*g[name].to_numpy()
        yield name,'width',w,0.
        # Use the same mean width only as a retrospective control.
        yield name+'_matched','width',w.mean(),0.
    for key,z in aux(h,a,px).items():
        yield key,'skew',2,z
        if key in ('mean122','distinct'):
            yield key+'_rev','skew',2,-z
            yield key+'_shift','shift',2,z
            yield key+'_alone','alone',2,z
def score(h,method,k,z,check=False):
    if method=='width':return h.eval(k)
    u=z[h.j];w=k/np.sqrt(h.n[h.j]-1)
    if method=='skew':pred=h.x[h.j]+w*(h.r+abs(h.r)*u)
    elif method=='shift':pred=h.x[h.j]+w*(h.r+.25*u)
    elif method=='alone':pred=h.x[h.j]+w*.25*u+1e-7*h.r
    else:raise ValueError(method)
    assert np.isfinite(pred).all() and np.max(abs(z))<1
    wins=matrix(pred,h.y,h.b,h.p)
    if check:assert abs(wins.sum()/h.den.sum()-roc_auc_score(h.y,pred))<1e-12
    return wins
def run():
    a=pd.read_csv(D/'raw.csv',index_col=0,float_precision='round_trip')
    px=prices(a);px.to_csv('Results/V193/prices.csv')
    rows=[];pairs=[];buf={}
    for tag in ['100','150','200','offset_75','offset_125','offset_175','frozen','validation','early']:
        h=Panel(tag,a)
        if tag=='early':
            masks=h.masks()
            buf['V190']=h.eval(2)-h.base
            buf['cubic']=h.eval(2,3)-h.base
        for name,m,k,z in generate(h,a,px):
            wins=score(h,m,k,z,tag in ('validation','100') and m=='skew')
            assert np.all(wins.diagonal()==h.base.diagonal())
            delta=wins-h.base
            rows.append(dict(tag=tag,name=name,k=np.mean(k),ref=h.auc,gain=delta.sum()/h.den.sum()))
            if tag=='early':
                buf[name]=delta
                pairs.append(dict(name=name,**{key:delta[u].sum()/h.den[u].sum() for key,u in masks.items()}))
    t=pd.DataFrame(rows);v=t.pivot(index='name',columns='tag',values='gain')
    v['main']=v[['100','150','200']].mean(axis=1)
    v['offset']=v.filter(like='offset').mean(axis=1)
    v=v.join(pd.DataFrame(pairs).set_index('name'))
    t.to_csv(E/'windows.csv',index=False);v.to_csv(E/'summary.csv')
    np.savez_compressed(E/'paired.npz',**buf)
    print(v[['main','offset','frozen','validation','far250','far275','cross','correct250','opp_ok275']].round(5).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()
