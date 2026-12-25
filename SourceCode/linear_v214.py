from ranks_v209 import TAGS,inputs,report,C,Panel,np,pd,Path,threadpool_limits
D=Path('Results/V214')
def load(data):
    a=data[0]
    src=pd.read_parquet(C/'features.parquet')
    assert np.all(src.Stk_enc.values==a.Stk_enc.values) and np.all(src.date_enc.values==a.date_enc.values)
    x=src.iloc[:,3:].to_numpy(float)
    n=np.bincount(src.date_enc);j=np.r_[0,n.cumsum()]
    moments=[]
    for day,(l,r) in enumerate(zip(j,j[1:])):
        t=x[l:r]
        t-=t.mean(0)
        t/=np.maximum(t.std(0),1.e-8)
        np.clip(t,-4,4,out=t)
        t-=t.mean(0)
        if day>=249:continue
        y=a.label.values[l:r];p=y.mean()
        moments.append(np.column_stack((t.T@t,t.T@((y-p)/max(.1,p*(1-p)))))/len(t))
    return x,j,np.cumsum(moments,axis=0)
def signals(h,x,j,stats):
    k=h.origin-1
    a=stats[k-1]/k
    t=x[j[h.days[0]]:j[h.days[-1]+1]]
    assert len(t)==len(h.d)
    out={}
    for key,sl in [('all',slice(None)),('own',slice(0,42)),('graph',slice(42,None))]:
        b=a[:,:-1][sl,sl]
        w=np.linalg.solve(b+np.eye(len(b)),a[sl,-1])
        out[key]=t[:,sl]@w
    out['change']=out['all']-out['own']
    return out
def run():
    data=inputs();obj=load(data)
    rows=[];days=[]
    for tag in TAGS:
        h=Panel(tag,data)
        for k,v in signals(h,*obj).items():
            for name,s in [(k,3*h.v+h.ranks(v)),(k+'_only',v)]:
                z,day,_=h.evaluate(s,tag=='validation')
                rows.append(dict(tag=tag,name=name,**z))
                days.append(pd.DataFrame(dict(tag=tag,name=name,day=h.days,baseline=h.daily,model=day,gain=day-h.daily)))
    report(D,rows,days)
if __name__=='__main__':
    with threadpool_limits(1):run()
