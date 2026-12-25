"""Independent checks for simplified degree score, all historical folds, and 25-day leave-out."""
from review_v227 import selected,inputs,np,pd,Path,threadpool_limits,TRAIN,expit,roc_auc_score
D=Path('Results/V230')
def run():
    f=pd.read_csv(D/'factors.csv',index_col=0,float_precision='round_trip')
    e=pd.read_csv('Results/V228/analyst.csv',index_col=0)
    exact=e.degree*np.sign(e.late)
    def ecdf(a):
        ref=np.sort(a[:49])
        return (ref.searchsorted(a,'left')+ref.searchsorted(a,'right')-49)/50
    np.testing.assert_array_equal(ecdf(exact),ecdf(f.simple))
    windows=pd.read_csv(D/'windows.csv',index_col=0)
    reports=pd.read_csv(D/'summary.csv',index_col=0)
    db=inputs(True);out=[]
    for tag in TRAIN+['offset_225','validation']:
        d,j,y,l,p,den,b,r,m=selected(db,tag)
        beta=ecdf(f.simple)[d]/(2*np.sqrt(np.diff(b)-1))
        baseline=m['V216'][d][j]+l
        for key,frac in [('V223_degree',0),('half_degree',.5),('degree',1)]:
            s=(1-frac)*m['V223'][d]+frac*m['V224'][d]+beta
            a=s[j]+l;auc=roc_auc_score(y,a)
            assert abs(auc-windows.at[key,tag])<1.e-11
            out.append(dict(tag=tag,key=key,auc=auc,error=auc-windows.at[key,tag]))
            if tag=='validation':
                q=reports.loc[key]
                daily=np.add.reduceat(expit(q.intercept+q.slope*a),b[:-1])/np.diff(b)
                assert ((daily>=.5)&(r>=.8)).sum()==q.up and ((daily<.5)&(r<=.2)).sum()==q.down
                minus=[]
                for i in range(25):
                    keep=j!=i
                    minus.append(roc_auc_score(y[keep],a[keep])-roc_auc_score(y[keep],baseline[keep]))
                assert abs(min(minus)-q.min1)<1e-11
    out=pd.DataFrame(out);out.to_csv(D/'checks.csv',index=False)
    print('checked',len(out),'max error',out.error.abs().max(),'corr',exact.corr(f.simple))
if __name__=='__main__':
    with threadpool_limits(1):run()
