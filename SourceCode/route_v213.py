"""Only dated stock order changes. No validation labels for expert selection."""
from ranks_v209 import C,TAGS,Panel,inputs,report,threadpool_limits,Path,pd,np
from scipy.special import ndtri
D=Path('Results/V213')
def rule(h,key,daily):
    with np.load(C/('experts_'+key+'_'+str(h.origin)+'.npz')) as f:
        take=(f['day']>=h.days[0])&(f['day']<=h.days[-1])
        np.testing.assert_array_equal(h.d,f['day'][take])
        bull,bear=[h.ranks(f[t][take]) for t in ('bull','bear')]
    def n(k):
        x=daily[k];j=h.origin-1
        return ndtri((np.searchsorted(np.sort(x.iloc[:j]),x)+.5)/(j+1))
    hard=(-n('G')+.75*n('T')+.25*n('run'))[h.d]>0
    p=(1+np.tanh(2*h.m))/2
    return dict(soft=p*bull+(1-p)*bear,hard=np.where(hard,bull,bear),equal=(bull+bear)/2,bull=bull,bear=bear)
def run():
    data=inputs();rows=[];days=[]
    daily=pd.read_csv('Results/V212/signals.csv',index_col=0)
    for tag in TAGS:
        h=Panel(tag,data)
        for key in ['own','all']:
            for t,a in rule(h,key,daily).items():
                for typ,s in [('',a),('_blend',h.v+h.ranks(a))]:
                    name=key+'_'+t+typ
                    out,day,o=h.evaluate(s,tag=='validation')
                    rows.append(dict(tag=tag,name=name,**out))
                    days.append(pd.DataFrame(dict(tag=tag,name=name,day=h.days,baseline=h.daily,model=day,gain=day-h.daily)))
        print(tag,flush=True)
    report(D,rows,days)
if __name__=='__main__':
    with threadpool_limits(1):run()
