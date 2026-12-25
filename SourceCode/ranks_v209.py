"""V209/210: keep V205 score multiset identical in every day; only reassign stocks."""
from dictionary_v208 import C,Path,pd,np,threadpool_limits
from audit_v206 import raw,proxies,pred,fast
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from confidence_v191 import matrix
import sys
TAGS=['100','150','200','validation','early','frozen','offset_75','offset_125','offset_175','offset_225']
def inputs():
    a=raw()
    f,b=proxies(a)
    x=pd.read_csv('Results/V191/raw.csv',index_col=0,float_precision='round_trip').x.values
    q=pd.read_csv('Results/V203/percentile.csv',index_col=0,float_precision='round_trip').blend.values
    return a,f,b,x,q
class Panel:
    def __init__(self,tag,data):
        self.tag=tag
        d,y,_,x,v,m,w=pred(*data[:4],tag)
        self.d=d;self.y=y;self.v=v;self.m=m
        self.days,self.n=np.unique(d,return_counts=True)
        self.idx=np.r_[0,self.n.cumsum()]
        self.base=x+w*(v+np.tanh(2*m)+data[4][d]/2)
        self.order=np.lexsort((v,d));self.z=self.base[self.order];self.zv=v[self.order]
        self.p=np.add.reduceat(y.astype(float),self.idx[:-1])
        self.den=np.outer(self.p,self.n-self.p)
        self.origin=100 if tag=='frozen' else self.days[0]
        self.ref=pd.read_csv('Results/V206/audit.csv').query("name=='double_blend'").set_index('tag').at[tag,'auc']
        assert abs(self.ref-fast(y,self.base))<1e-12
        self.daily=self.daily_auc(self.order)
    def load(self,key):
        with np.load(C/(key+'_'+str(self.origin)+'.npz')) as f:
            mask=(f['day']>=self.days[0])&(f['day']<=self.days[-1])
            np.testing.assert_array_equal(self.d,f['day'][mask])
            return f['pred'][mask]
    def ranks(self,signal):
        assert np.isfinite(signal).all()
        return np.concatenate([(2*rankdata(signal[i:j])-1)/(j-i)-1 for i,j in zip(self.idx,self.idx[1:])])
    def daily_auc(self,o):
        return (np.add.reduceat(self.y[o]*(self.zv/2),self.idx[:-1])*self.n/self.den.diagonal()+.5)
    def evaluate(self,s,verify=False):
        order=np.lexsort((self.v,s,self.d))
        # Fixed per-date, sorted V205 scores including any original ties
        y=self.y[order]
        auc=fast(y,self.z)
        day=self.daily_auc(order)
        if verify:
            np.testing.assert_array_equal(self.d[order],self.d)
            assert abs(roc_auc_score(y,self.z)-auc)<1e-12
            for i in [0,len(self.days)-1]:
                k=slice(self.idx[i],self.idx[i+1])
                assert abs(roc_auc_score(y[k],self.z[k])-day[i])<1e-12
        within=np.sum((day-self.daily)*self.den.diagonal())/self.den.sum()
        return dict(auc=auc,ref=self.ref,gain=auc-self.ref,daily=day.mean(),old_daily=self.daily.mean(),daily_gain=(day-self.daily).mean(),
            win=(day>self.daily).mean(),same=within,cross=auc-self.ref-within),day,order
    def wins(self,o):
        return matrix(self.z,self.y[o].astype('int64'),self.idx,self.p.astype('int64'))
def report(dest,rows,days):
    results=pd.DataFrame(rows);results.to_csv(dest/'windows.csv',index=False)
    pd.concat(days).to_csv(dest/'daily.csv',index=False)
    tab=results.pivot(index='name',columns='tag',values='gain')
    tab['main']=tab[['100','150','200']].mean(axis=1)
    if 'offset_75' in tab:tab['off']=tab[['offset_75','offset_125','offset_175']].mean(axis=1)
    tab['main_daily']=results[results.tag.isin(['100','150','200'])].groupby('name').daily_gain.mean()
    tab['val_daily']=results[results.tag=='validation'].set_index('name').daily_gain
    tab.to_csv(dest/'summary.csv')
    print(tab.round(6).to_string(),flush=True)
def run(variants,dest,tags):
    data=inputs();rows=[];days=[]
    for tag in tags:
        h=Panel(tag,data)
        for key in variants:
            a=h.ranks(h.load(key))
            for name,s in [(key,a),(key+'_blend',a+h.v)]:
                out,day,o=h.evaluate(s,tag in ['100','validation'])
                rows.append(dict(tag=tag,name=name,**out))
                days.append(pd.DataFrame(dict(tag=tag,name=name,day=h.days,baseline=h.daily,model=day,gain=day-h.daily)))
        print(tag,flush=True)
    report(dest,rows,days)
if __name__=='__main__':
    with threadpool_limits(1):
        if 'extra' in sys.argv:run(['fast','clean'],Path('Results/V210'),TAGS[:5])
        else:run(['own','all'],Path('Results/V209'),TAGS)
