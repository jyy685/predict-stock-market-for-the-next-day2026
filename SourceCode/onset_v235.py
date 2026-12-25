"""Post hoc checks with rolling cutoffs. Does the weakest group warn in advance?"""
from lead_v232 import data,get,da,G,np,pd,Path,threadpool_limits
D=Path('Results/V235')
def run():
    db=data(True);hist,f,truth=db
    d,_,_,_,_,_,_,_,_,m=get(db,'early')
    now=hist[0][0].breadth.values
    scores=m['V230'];assert np.array_equal(d,np.arange(50,275))
    day=np.arange(275);on=truth.market.values<=.2
    rows=[];results=[]
    for pct in [20,25,30]:
        b=np.array([[f[str(pct)+key+str(i)].values for i in range(5)] for key in G])
        diff=b[:,0]-b[:,1];gap=b[1:]-b[:1]
        collapse=(abs(gap[:,1:]).mean(1)-abs(gap[:,0])).mean(0)
        vals={'market':now,'previous':b[:,1].mean(0),'weakest':b[:,0].min(0),'other_min':b[[0,2],0].min(0),'worst_change':diff.min(0),
            'dispersion':-np.ptp(b[:,0],axis=0),'convergence':-collapse,'V230_early':scores}
        prev=np.average(b[:,1],axis=0,weights=np.array([f[str(pct)+k+'_n'].values for k in G]))
        vals['previous']=prev
        for start in [100,150,200,250]:
            train=(day>=50)&(day<start-1)&(now>.2)
            test=(day>=start)&(day<start+50)&(now>.2)
            def rank(x):
                z=np.sort(x[train]);return (np.searchsorted(z,x,'left')+np.searchsorted(z,x,'right')+1)/(2*(len(z)+1))
            v=dict(vals)
            v['level_change']=(rank(v['weakest'])+rank(v['worst_change']))/2
            v['market_change']=(rank(now)+rank(now-prev))/2
            v['other_change']=(rank(v['other_min'])+rank(diff[[0,2]].min(0)))/2
            for name,x in v.items():
                th=np.quantile(x[train],.2)
                flag=x<=th
                for i in day[test]:
                    rows.append(dict(pct=pct,name=name,start=start,day=i,score=x[i],cut=th,warning=int(flag[i]),event=int(on[i])))
    r=pd.DataFrame(rows)
    r.to_csv(D/'alerts.csv',index=False)
    for (pct,name),a in r.groupby(['pct','name']):
        for start in [0,100,150,200,250]:
            t=a[a.start==start] if start else a[a.start<250]
            event=t.event.values.astype(bool)
            results.append(dict(pct=pct,name=name,start=start,n=len(t),events=event.sum(),hits=t.warning.values[event].sum(),false=t.warning.values[~event].sum(),
                  auc=da(t.score.values,event),days=' '.join(map(str,t.loc[(t.event==1)&(t.warning==1),'day']))))
    s=pd.DataFrame(results);s.to_csv(D/'stats.csv',index=False)
    print(s[(s.pct==25)&s.start.isin([0,250])].round(4).to_string(index=False))
    a=f.loc[[251,253,259],[str(25)+k+str(i) for k in G for i in [2,1,0]]].copy()
    a['today']=now[a.index];a['next']=truth.market.loc[a.index]
    a.to_csv(D/'cases.csv')
if __name__=='__main__':
    with threadpool_limits(1):run()
