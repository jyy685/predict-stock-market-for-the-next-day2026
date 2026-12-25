"""Exploratory Train-only panel. Reuse label-free, same-snapshot descriptors."""
from states_v222 import read,panel,auc,extreme,matrix,TRAIN,Path,pd,np,threadpool_limits,expit,roc_auc_score
D=Path('Results/V226')
def pct(v):
    v=np.asarray(v)
    assert np.isfinite(v).all()
    return np.sign(v[:,None]-v[:49]).sum(1)/50
def inputs(val=False):
    data=read(val);z=data[0]
    fields=pd.concat([pd.read_csv(f'Results/V{x}/features.csv',index_col=0) for x in ([109,115] if val else [109])])
    oc=pd.concat([pd.read_csv(f'Results/V225/{s}.csv',index_col=0,float_precision='round_trip') for s in (['Train','Validation'] if val else ['Train'])])
    spread=pd.read_csv('Results/V224/daily.csv',index_col=0,nrows=len(z)).spread
    for t in [fields,oc,spread]:assert t.index.equals(z.index)
    np.testing.assert_allclose(oc.raw_x,z.X,rtol=0,atol=1e-12)
    return data,fields,oc,spread
def model(z,fields,oc,spread,m,prefix):
    x=z.X.values
    w=1/np.sqrt(z.n.values-1)
    gate=(1+pct(abs(z.wing.values)))/2
    l=np.log(spread.values)
    u=(l-l[:prefix].mean())/l[:prefix].std()
    a=u[:prefix]
    shift=u*(a@x[:prefix])/(a@a+prefix*.1)
    cap=np.clip(shift,shift[:prefix].min(),shift[:prefix].max())
    B=m['V216'];W=m['wing'];R=W-(1-gate/2)*cap
    out={'V216':B,'V223':W,'V224':R,'half':m['half']}
    old=sum(pct(z[k]) for k in 'HAC')
    for stem in ['actual','null32','excess32']:
        out['replace_'+stem]=B+w*(sum(pct(oc[stem+k]) for k in 'HAC')-old)/4
    terms={k:oc[k] for k in ['raw_asym','size_asym','size_sym','size_x','raw_sym','raw_bend','size_bend']}
    terms['size_change']=oc.size_x-z.X
    for stem in ['actual','null32','excess32']:
        for key in ['loss','side','tilt','A','C','H']:
            terms[stem+key]=oc[stem+key]
    for h in [8,32,128]:
        terms['pair'+str(h)]=oc['pairs'+str(h)]/oc.live
    for k in ['hot_loc','hot_up','hot_gap','body_up','gap_up','accelerate','analyst_change','analyst_late','analyst_lag','analyst_bias','industry_lag','compression']:
        terms[k]=fields[k]
    terms['late_gap']=fields.analyst_late-fields.hot_loc
    terms['flow_gap']=fields.analyst_central-fields.hot_up
    terms['sync_flow']=fields.analyst_change*np.sign(fields.hot_up)
    terms['sync_late']=fields.analyst_change*np.sign(fields.analyst_late)
    for key,v in terms.items():
        q=pct(v)
        for sign in [-1,1]:
            out[key+('+' if sign==1 else '-')]=B+sign*w*q/2
    return out
def get(db,tag):
    data,fields,oc,spread=db
    days,j,y,l,p,den,b,rate,m=panel(data,tag)
    prefix=99 if tag=='frozen' else days.min()-1
    assert prefix<=249
    return days,j,y,l,p,den,b,rate,model(data[0],fields,oc,spread,m,prefix)
def run():
    db=inputs(False);ref=pd.read_csv('Results/V224/windows.csv',index_col=0)
    rows=[]
    for tag in TRAIN[:7]:
        d,j,y,l,p,den,b,r,sc=get(db,tag)
        for k,v in sc.items():
            s=v[d];T=matrix(s[j]+l,y,b,p)
            q=auc(T,den)
            if k in ['V216','V223','V224']:
                assert abs(q-ref.at['spread_bounded' if k=='V224' else k,tag])<1.e-11
            if k=='V216':base=T
            far=np.outer(r>=.8,r<=.2);far=far|far.T
            rows.append(dict(name=k,tag=tag,auc=q,gain=auc(T-base,den),ext=auc(T-base,den,far),day=extreme(s,r)))
        print(tag,flush=True)
    t=pd.DataFrame(rows);t.to_csv(D/'train.csv',index=False)
    u=t.pivot(index='name',columns='tag',values='gain')
    u['main']=u[TRAIN[:3]].mean(1);u['off']=u[TRAIN[3:6]].mean(1)
    u['minimum']=u[TRAIN[:7]].min(1)
    u['ext']=t[t.tag.isin(TRAIN[:3])].groupby('name').ext.mean()
    u['ext_frozen']=t[t.tag=='frozen'].set_index('name').ext
    u=u.sort_values('main',ascending=False)
    u.to_csv(D/'summary.csv')
    print(u[['100','150','200','main','off','frozen','minimum','ext','ext_frozen']].head(19).round(5).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()
