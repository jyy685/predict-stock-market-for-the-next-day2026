"""Pair-count decomposition of V240. All comparable positive/negative pairs, ties half."""
from v241_resist import *
P=Path('Results/V245')
def analyze(split,db):
    base=pd.read_csv(D/(split+'_pred.csv')).set_index(['day','side','kind'])
    rows=[];simrows=[]
    for side,days in db.items():
        for start in ([250] if split=='Validation' else range(100,250,25)):
            tr=[d for d in days if d<start-5]
            n=sum(len(days[d][1]) for d in tr)
            xx,xy,H,U=[sum(days[d][k] for d in tr) for k in [4,5,6,7]]
            b=np.linalg.solve(xx+.001*n*np.diag(np.r_[0.,np.ones(len(xy)-1)]),xy)
            short=U[:,0]/(H[:,0,0]+.001*n)
            for d in range(start,start+25):
                if d not in days:continue
                B,y,F,kind,*_=days[d]
                total=y.sum()*(len(y)-y.sum())
                if total==0:continue
                plain=(B@b)[:,None];old=plain+F[:,:,0]*short
                scores=np.column_stack([plain,old])
                amounts={};weights={}
                for group in ('all','stay','recent','rebound'):
                    mask=kind==group if group!='all' else np.ones(len(y),bool)
                    yy=y[mask];weight=yy.sum()*(len(yy)-yy.sum())/total
                    weights[group]=weight
                    if not weight:
                        amounts[group]=np.zeros(100);continue
                    a=auc(yy,scores[mask])
                    amounts[group]=(a[1:]-a[0])*weight
                    np.testing.assert_allclose(a[1]-a[0],base.loc[(d,side,group),'v240_gain'],atol=1.e-10)
                for s in [amounts,weights]:
                    s['within']=s['stay']+s['recent']+s['rebound']
                    s['cross']=s['all']-s['within']
                for group,m in amounts.items():
                    rows.append(dict(day=d,start=start,side=side,group=group,share=weights[group],contribution=m[0]))
                    simrows.append(m)
    r=pd.DataFrame(rows);z=np.stack(simrows)
    tab=[]
    for (side,group),g in r.groupby(['side','group']):
        v=g.contribution;sim=z[g.index].mean(0)
        m=g.groupby('start').contribution.mean()
        tab.append(dict(side=side,group=group,days=len(v),share=g.share.mean(),gain=v.mean(),wins=(m>0).sum(),min_drop_3=(v.sum()-v.nlargest(3).sum())/(len(v)-3),null=sim[1:].mean(),p=(1+(sim[1:]>=sim[0]).sum())/100))
    r.to_csv(P/(split+'_daily.csv'),index=False)
    a=pd.DataFrame(tab);a.to_csv(P/(split+'_summary.csv'),index=False)
    print(a.round(7).to_string(index=False))
if __name__=='__main__':
    split=sys.argv[1];assert split in ['Train','Validation']
    with threadpool_limits(1):analyze(split,make(split))
