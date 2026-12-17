"""Fixed one-statistic candidates. Paired replay on exactly the same dates."""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from stat_v135 import OUT as HIST,auc,labels,make
from geometry_v130 import plan,context,SCENES
from review_v131 import get
from fast_v132 import subset_auc
from pair_scores_v36 import Table
OUT=Path('Results/V136')
EXTRA=['nz.f014.entropy','raw.f014.entropy','price.intra.meanabs','price.ret.meanabs','price.ret.abs90']
def inputs():
    picks=pd.read_csv(HIST/'locked.csv')
    items=pd.concat([picks,pd.DataFrame(dict(field=EXTRA,sign=1,type='extra'))],ignore_index=True)
    pos=items.groupby(['field','sign'],sort=False).type.agg('+'.join).reset_index()
    if not (HIST/'Validation.csv').exists():make('Validation')
    f=pd.concat([pd.read_csv(HIST/(part+'.csv'),index_col=0,float_precision='round_trip') for part in ('Train','Validation')])
    label=pd.concat([labels(part) for part in ('Train','Validation')])
    assert f.index.equals(label.index)
    x=f[pos.field].to_numpy()*pos.sign.to_numpy()
    assert np.isfinite(x).all()
    return pos,x,*label.to_numpy(float).T
def ref(tag):
    t,names=get(tag)
    j=names.index('V122')
    return Table(t.days,t.wins[[j]],t.den)
def daily_draw(x,p,n,ix):
    # For dates i<j, signed AUC excess is (P_i*N_j-P_j*N_i)/2 times relative score sign.
    i,j=np.triu_indices(ix.shape[1],1)
    a,b=ix[:,i],ix[:,j]
    num=(p[a]*n[b]-p[b]*n[a])*.5
    den=p[ix].sum(1)*(n-p)[ix].sum(1)
    return .5+np.column_stack([(np.sign(v[a]-v[b])*num).sum(1)/den for v in x.T])
def run():
    pos,x,p,n=inputs()
    def local(a,b):return auc(x[a:b],p[a:b],n[a:b])
    for k in (100,150,200):
        t=ref(str(k))
        assert np.array_equal(t.days,np.arange(k,k+50))
        pos['fold'+str(k)]=local(k,k+50)
        pos['d'+str(k)]=pos['fold'+str(k)]-t.complete()[0]
    pos['mean3']=pos[['fold100','fold150','fold200']].mean(1)
    pos['gain3']=pos[['d100','d150','d200']].mean(1)
    pos['wins3']=(pos[['d100','d150','d200']]>0).sum(1)
    r=ref('frozen')
    pos['frozen']=local(150,250)-r.complete()[0]
    pos['last75']=local(175,250)
    pos['gain75']=pos.last75-r.subset(r.days>=175).complete()[0]
    pos['validation']=local(250,275)
    pos['val_gap']=pos.validation-ref('long_validation').complete()[0]
    pos['valid_loo_min']=np.min([auc(np.delete(x[250:],k,axis=0),np.delete(p[250:],k),np.delete(n[250:],k)) for k in range(25)],axis=0)
    h=context()
    rows=[]
    t=ref('long_early')
    for length,k in [(200,16),(225,18)]:
        g=t.subset(t.days<50+length)
        sims=[]
        for scene in SCENES:
            ix=plan(g.days,h,scene,k,seed=3217)
            v=daily_draw(x,p,n,g.days[ix])
            a=subset_auc(g,ix)
            if scene=='uniform':
                for l in (0,-1):
                    ids=g.days[ix[l]]
                    obs=np.concatenate([np.repeat([1.,0.],[int(p[t]),int(n[t]-p[t])]) for t in ids])
                    for col in (0,10,x.shape[1]-1):
                        np.testing.assert_allclose(roc_auc_score(obs,np.repeat(x[ids,col],n[ids].astype(int))),v[l,col],rtol=0,atol=1e-12)
                if k==18:
                    pos['uniform18']=v.mean(0)
                    pos['u69']=(v>=.69).mean(0)
                    pos['u05']=np.quantile(v,.05,axis=0)
                    pos['u95']=np.quantile(v,.95,axis=0)
                    np.savez_compressed(OUT/'simulation.npz',auc=v,base=a[:,0],days=g.days[ix])
            diff=v-a
            sims.append(diff)
            for i in range(x.shape[1]):
                rows.append(dict(k=k,scene=scene,field=pos.field[i],sign=pos.sign[i],auc=v[:,i].mean(),
                      base=a.mean(),gain=diff[:,i].mean(),win=(diff[:,i]>0).mean(),at69=(v[:,i]>=.69).mean()))
        pos['d'+str(k)]=np.vstack(sims).mean(0)
        pos['win'+str(k)]=(np.vstack(sims)>0).mean(0)
        pos['min'+str(k)]=np.min([z.mean(0) for z in sims],0)
    pos['passed']=(pos.gain3>=.01)&(pos.gain75>=.01)&(pos.wins3>=2)&(pos.val_gap>=-.01)&(pos.d18>=.01)&(pos.win18>=.60)&(pos.type!='extra')
    pos.to_csv(OUT/'candidates.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'scenarios.csv',index=False)
    cols=['field','sign','type','mean3','last75','gain75','validation','uniform18','u69','d18','win18','passed']
    print(pos[pos.type.str.contains('fixed')][cols].round(5).to_string(index=False))
    print(pos.nlargest(9,'d18')[cols].round(5).to_string(index=False))
    print(pos.nlargest(5,'validation')[cols].round(5).to_string(index=False))
    print('passes',pos.passed.sum(),'n',len(pos),'base75',r.subset(r.days>=175).complete())
if __name__=='__main__':
    with threadpool_limits(1):run()

