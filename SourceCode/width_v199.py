from extremes_v197 import Study,setup,tags,Path,np,pd,threadpool_limits,summarize,roc_auc_score
A=Path('Results/V198');B=Path('Results/V199')
def shape(h):
    yield 'sym',h.mean,h.r
    yield 'half',h.mean,(h.r+h.dev)/2
    for j in [0,2]:
        yield 'level'+str(j),j*h.mean,h.dev
    for j in [.5,1.5]:
        yield 'width'+str(j),h.mean,j*h.dev
    yield 'V188',np.zeros(len(h.d)),1.e-7*h.r/h.unit[h.j]
def indicators(data):
    a,px,f=data
    u=pd.DataFrame(dict(J=a['tail'],lag=f.ext5,span=f.span,sector=f.industry_sync))
    def pct(s):
        t=np.sort(s.iloc[:49])
        return (np.searchsorted(t,s,'left')+np.searchsorted(t,s,'right')+1)/100
    return u.apply(pct)
def protect(h,idx):
    x=idx.loc[h.d].copy();x['absM']=abs(h.M)
    for k,s in x.items():
        # Above the historical median, reduce width by up to 50%.
        cut=np.maximum(s.to_numpy()-.5,0.)
        yield k,1-cut
        yield k+'_rev',1+cut
        yield k+'_control',np.full(len(s),1-cut.mean())
def run():
    data=setup();idx=indicators(data);idx.to_csv(B/'percentile.csv')
    rows=[];signals=[];gates=[];buf={}
    for tag in tags:
        h=Study(tag,data)
        for k,c,r in shape(h):
            z=h.compute(c,r,tag in ('100','validation'))
            if k=='V188':np.testing.assert_array_equal(z,h.base-h.ref)
            rows.append(dict(name=k,tag=tag,**h.report(z)))
            if tag=='early':buf[k]=z
        if tag in ['early','validation']:
            risk=idx.loc[h.d].copy();risk['absM']=abs(h.M)
            for start,end in ([(50,149),(150,249),(50,249)] if tag=='early' else [(250,274)]):
                m=(h.d>=start)&(h.d<=end)
                y=abs(h.rate[m]-.5)>=.30-1e-12
                for name,v in risk.items():
                    s=v.values[m];alert=s>=.8
                    signals.append(dict(name=name,start=start,end=end,events=y.sum(),auc=roc_auc_score(y,s),
                       active=alert.sum(),hits=(alert&y).sum(),avg=s.mean()))
        for k,w in protect(h,idx):
            z=h.compute(h.mean,w[h.j]*h.dev)
            gates.append(dict(name=k,tag=tag,width=w.mean(),**h.report(z)))
            if tag=='early':buf[k]=z
        print(tag,flush=True)
    summarize(rows,A);summarize(gates,B)
    t=pd.DataFrame(signals);t.to_csv(B/'events.csv',index=False)
    print(t.pivot(index='name',columns=['start','end'],values='auc').round(3))
    np.savez_compressed(B/'early.npz',**buf)
if __name__=='__main__':
    with threadpool_limits(1):run()
