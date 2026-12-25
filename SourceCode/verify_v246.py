"""Historical performance of the frozen final candidates. No test data."""
from close_v246 import D,csv,read,scores,describe,COLS,threadpool_limits
from ranks_v209 import inputs,pred,roc_auc_score,np,pd
from scipy.special import expit
import pyarrow.parquet as pq
def run():
    cfg=read(D/'freeze.json'); data=inputs()
    h=csv(D/'history.csv').values
    a=pd.read_parquet('Validation.parquet',columns=COLS).sort_values(['date_enc','Stk_enc'])
    rel=pq.ParquetFile('Relation.parquet',read_dictionary=['relation'])
    d,y,_,_,_,m,_=pred(*data[:4],'validation')
    v=np.load('outputs/v21/validation.npz')['V19']
    u=v-pd.Series(v).groupby(d).transform('mean').values+m
    records=[];counter=[]
    for day,g in a.groupby('date_enc'):
        z=describe(g,rel);top=scores(g,u[d==day],z,h)
        s=top['size'];base=top['V216']
        c=cfg['methods']['size']
        no=scores(g,v[d==day],z,h)['size']
        shift=np.sign(z[8]-h[:49,8]).sum()/(100*np.sqrt(len(g)-1))
        lab=y[d==day]
        prob=expit(c['intercept']+c['slope']*s)
        counter.append(pd.DataFrame(dict(day=day,y=lab,prob=prob,size=s,no_size=s-shift,no_sync=no,V216=base)))
        records.append(dict(day=day,rate=lab.mean(),pred=prob.mean(),auc=roc_auc_score(lab,s),n=len(g),brier=((prob-lab)**2).mean(),size_shift=shift))
    r=pd.DataFrame(records);r.to_csv(D/'val_daily.csv',index=False)
    p=pd.concat(counter);t=p.y
    print({k:roc_auc_score(t,p[k]) for k in ['size','no_size','no_sync','V216']})
    print('daily',r.auc.mean(),'avg',p.prob.mean(),'actual',t.mean(),'loss',((p.prob-t)**2).mean())
    print(r.loc[r.rate.sub(r.pred).abs().nlargest(5).index].to_string(index=False))
    pd.DataFrame([dict(variant=k,auc=roc_auc_score(t,p[k]),daily=r.auc.mean()) for k in ['size','no_size','no_sync','V216']]).to_csv(D/'ablation.csv',index=False)
    assert abs(roc_auc_score(t,p['size'])-.713307023146626)<1.e-11
    assert abs(roc_auc_score(t,p['no_size'])-.7082126098344954)<1.e-11
    source=read(D/'manifest.json')['files']; rows=[]
    for i,(k,tm,mark) in enumerate([('net','09:17:19',.70149),('degree','09:18:01',.69875),('size','09:18:36',.72225)]):
        fn=cfg['methods'][k]['file']
        assert any(fn in q and 'Complete' in q and str(mark) in q for q in (D/'display.txt').read_text(encoding='utf-8-sig').splitlines())
        auc=csv(D/'replay.csv').query("model==@k and tag=='validation'").auc.iloc[0]
        rows.append(dict(clicked_bjt='2026-12-22 '+tm,file=fn,status='Complete',validation=auc,public_score=mark,vs_V216=round(mark-.70762,5),before=3-i,after=2-i,selection='0/2',sha256=source[fn]))
    pd.DataFrame(rows).to_csv(D/'reported.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(1):run()
