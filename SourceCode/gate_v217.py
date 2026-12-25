from ranks_v209 import TAGS,inputs,report,C,Panel,np,pd,Path,threadpool_limits
D=Path('Results/V217')
def run():
    data=inputs();rows=[];days=[]
    b=data[2].values
    for tag in TAGS:
        h=Panel(tag,data)
        for key in ('all','own'):
            q=h.ranks(h.load(key))
            y=b[h.d];u=y>.5;m=h.m>0
            for name,s in dict(up=u,positive=m,both=u&m,opposed=u!=m,mixed=(y>=.2)&(y<=.8),fraction=y).items():
                a=q*s+h.v*(1-s) if name=='fraction' else np.where(s,q+h.v,h.v)
                z,t,_=h.evaluate(a,tag=='validation')
                k=key+'_'+name
                rows.append(dict(tag=tag,name=k,active=np.count_nonzero(s[h.idx[:-1]]),**z))
                days.append(pd.DataFrame(dict(tag=tag,name=k,day=h.days,baseline=h.daily,model=t,gain=t-h.daily)))
    report(D,rows,days)
if __name__=='__main__':
    with threadpool_limits(1):run()
