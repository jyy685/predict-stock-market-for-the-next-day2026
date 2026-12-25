"""Development on Train only; group lead/lag direction and paired AUC."""
from groups_v231 import raw_signals,G
from review_v227 import inputs,selected,pct,auc,matrix,np,pd,Path,threadpool_limits,TRAIN,roc_auc_score
D=Path('Results/V232')
def data(valid):
    splits=['Train']+(['Validation'] if valid else [])
    def table(suffix):
        return pd.concat([pd.read_csv('Results/V231/'+s+suffix+'.csv',index_col=0,float_precision='round_trip') for s in splits])
    return inputs(valid),table(''),table('_outcomes')
def get(db,tag):
    a,f,y0=db
    d,j,y,l,p,den,b,r,m=selected(a,tag)
    np.testing.assert_allclose(r,y0.market.values[d],rtol=0,atol=1.e-12)
    n=a[0][0].n.values
    w=.5/np.sqrt(n-1)
    deg=w*pct(f.degree);base=(m['V223']+m['V224'])/2+deg
    scores=dict(V216=m['V216'],V230=base,full=m['V224']+deg,zero=m['V223']+deg)
    return d,j,y,l,p,den,b,r,w,scores
def da(s,down):
    if down.sum()==0 or down.all():return np.nan
    a=s[down];b=s[~down]
    return (1-np.sign(a[:,None]-b).mean())/2
def timing(db,valid=False):
    hist,f,truth=db
    rows=[];conditions=[]
    for pct0 in [20,25,30]:
        for key in G:
            z=str(pct0)+key
            c=f[[z+str(i) for i in range(5)]].values
            for other in G:
                if key==other:continue
                src=str(pct0)+other
                v=f[[src+str(i) for i in range(5)]].values
                for t in ([250] if valid else [100,150,200]):
                    tr=np.arange(t-1);va=np.arange(t,min(t+50,len(c)))
                    y=truth[z].values
                    x=np.column_stack((np.ones(len(y)),c[:,0],c[:,1:].mean(1)))
                    g=v[:,0]-c[:,0]
                    X=np.column_stack((x,g))
                    a=np.linalg.lstsq(x[tr],y[tr],rcond=None)[0]
                    b=np.linalg.lstsq(X[tr],y[tr],rcond=None)[0]
                    y0=x[va]@a;y1=X[va]@b
                    rows.append(dict(pct=pct0,target=key,source=other,start=t,coef=b[-1],base=np.mean((y[va]-y0)**2),gain=np.mean((y[va]-y0)**2-(y[va]-y1)**2)))
            now=hist[0][0].breadth.values
            for lo,hi in ([(250,275)] if valid else [(0,100),(100,250)]):
                nxt=truth.market.values
                sel=(np.arange(len(nxt))>=lo)&(np.arange(len(nxt))<hi)
                for group,test in [('down',nxt<=.2),('onset',(nxt<=.2)&(now>.2)),('rest',nxt>.2),('control',(nxt>.2)&(now>.2))]:
                    ix=sel&test
                    h=c[ix];avg=h.mean(0) if ix.any() else np.full(5,np.nan)
                    conditions.append(dict(pct=pct0,group=key,start=lo,condition=group,n=ix.sum(),**{'lag'+str(i):a for i,a in enumerate(avg)},next=truth[z].values[ix].mean() if ix.any() else np.nan))
    p=Path('Results/V231')
    tag='Validation' if valid else 'Train'
    pd.DataFrame(rows).to_csv(p/(tag+'_timing.csv'),index=False)
    pd.DataFrame(conditions).to_csv(p/(tag+'_patterns.csv'),index=False)
def run():
    db=data(False)
    timing(db)
    signals={k:pct(v) for k,v in raw_signals(db[1]).items()}
    ref=pd.read_csv('Results/V230/windows.csv',index_col=0)
    out=[]
    for tag in TRAIN[:7]:
        d,j,y,l,p,den,b,r,w,m=get(db,tag)
        B=m['V230'][d];R=matrix(B[j]+l,y,b,p)
        assert abs(auc(R,den)-ref.at['half_degree',tag])<1.e-11
        now=db[0][0][0].breadth.values[d]>.2
        for k,v in signals.items():
            for sign in [1,-1]:
                s=B+sign*w[d]*v[d]
                T=matrix(s[j]+l,y,b,p)
                far=np.outer(r<=.2,r>=.8);far=far|far.T
                out.append(dict(tag=tag,name=k+('+' if sign==1 else '-'),gain=auc(T-R,den),down=da(s,r<=.2)-da(B,r<=.2),
                    first=da(s[now],r[now]<=.2)-da(B[now],r[now]<=.2),ext=auc(T-R,den,far)))
        print(tag,flush=True)
    t=pd.DataFrame(out);t.to_csv(D/'folds.csv',index=False)
    q=t.pivot(index='name',columns='tag',values='gain')
    q['main']=q[TRAIN[:3]].mean(1);q['off']=q[TRAIN[3:6]].mean(1)
    q['min']=q[TRAIN[:7]].min(1);q['wins']=(q[TRAIN[:7]]>0).sum(1)
    for key in ['down','first','ext']:q[key]=t[t.tag.isin(TRAIN[:3])].groupby('name')[key].mean()
    q=q.sort_values('main',ascending=False);q.to_csv(D/'screen.csv')
    print(q[['main','off','frozen','wins','down','first','ext']].head(14).round(5).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()

