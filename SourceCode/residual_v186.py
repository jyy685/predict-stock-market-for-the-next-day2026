"""Tail participation after subtracting a rank-moment component. Historical only."""
from stress_v183 import inputs,pd,np,Path,threadpool_limits,roc_auc_score
from anchor_v181 import rank,corr
D=Path('Results/V186')
def make():
    rows=[]
    for file in ['Train','Validation']:
        data=pd.read_parquet(file+'.parquet',columns=['date_enc','feature013','feature011'])
        for i,g in data.groupby('date_enc'):
            r=rank(g.feature013.to_numpy())*2
            t=rank(g.feature011.to_numpy())*2
            s=-corr(r*r,t);c=corr(r,t)
            q=dict(d=i)
            for name,h,e in [('narrow',.2,.05),('wide',.3,.1)]:
                hot=(t+1)/2>1-h
                edge=abs(r)>1-2*e
                j=edge[hot].mean()
                a=1-2*e
                beta=np.sqrt(15)*(1-h)*(a-a**3)/2
                gamma=np.mean((edge-edge.mean())*(r*r-(r*r).mean()))/(r*r).std()*t[hot].mean()/t.std()
                pos=np.mean(r[hot]>a);neg=np.mean(r[hot]<-a)
                q.update({name+'_'+k:v for k,v in dict(raw=j,project=j+beta*s,exact=j+gamma*s,
                    polar=j+beta*(s+np.hypot(s,c)),one=2*max(pos,neg),energy=np.sqrt(2*(pos**2+neg**2))).items()})
            rows.append(q)
    return pd.DataFrame(rows).set_index('d')
def run():
    s,l=inputs()
    y=(l.p/l.n).to_numpy()
    z=make()
    a=pd.read_csv('Results/V179/daily.csv',index_col=0)
    f=pd.read_csv('Results/V185/scores.csv',index_col=0)
    for name,beta,j in [('narrow',np.sqrt(15)*.8*(.9-.9**3)/2,f.h20_e5),('wide',np.sqrt(15)*.7*(.8-.8**3)/2,f.h30_e10)]:
        np.testing.assert_allclose(z[name+'_raw'],j,atol=1e-13)
        z[name+'_var']=j+beta*a.odd_power
        z[name+'_signed']=j+beta*a.S*a.b
        z[name+'_anchor']=j+beta*(s.V174-s.anchor)
    z.to_csv(D/'signals.csv')
    rows=[];cross=[]
    for name,v in z.items():
        q=v.to_numpy()
        event=(y>=.8)|(y<=.2)
        j=np.arange(250,275);i=np.arange(50,250)
        change=np.sign(q[j,None]-q[i][None,:])
        u=event[j,None].astype(int)-event[i][None,:].astype(int)
        cross.append(dict(key=name,shift=(q[j].mean()-q[:250].mean())/q[:250].std(),higher=(change.mean()+1)/2,cross=.5+.5*(change*u).sum()/abs(u).sum()))
        for lo,hi in [(50,150),(150,250),(50,250),(250,275)]:
            n=49 if lo<250 else 249
            flag=q[lo:hi]>=np.quantile(q[:n],.8)
            ev=event[lo:hi]
            rows.append(dict(key=name,start=lo,last=hi-1,event_auc=roc_auc_score(ev,q[lo:hi]),
                        alerts=flag.sum(),hits=(flag&ev).sum(),events=ev.sum(),false=(flag&~ev).sum()))
    x=pd.DataFrame(rows);w=pd.DataFrame(cross).set_index('key')
    x.to_csv(D/'events.csv',index=False);w.to_csv(D/'transfer.csv')
    print(w.join(x.query('start==50 and last==249').set_index('key')[['event_auc','alerts','hits']].add_prefix('tr_')).join(x.query('start==250').set_index('key')[['event_auc','alerts','hits']].add_prefix('va_')).round(4).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()
