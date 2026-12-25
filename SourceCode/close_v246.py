from final_market import *
from manual_v174 import sha,save,stamp,io,sys,Path,json
from threadpoolctl import threadpool_limits
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
from itertools import combinations
D=Path('Results/V246')
base=next(Path('Results/V122').glob('Submission_V122*.csv'))
def csv(p,**args):return pd.read_csv(p,float_precision='round_trip',**args)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
spec={'net':('V227','V216_net','Submission_V246_A_edge.csv'),
      'degree':('V230','V223_degree','Submission_V246_B_degree.csv'),
      'size':('V230','size','Submission_V246_C_size.csv')}
def freeze():
    from ranks_v209 import inputs,pred,TAGS
    data=inputs()
    rel=pq.ParquetFile('Relation.parquet',read_dictionary=['relation'])
    g=pd.concat([pd.read_parquet(k+'.parquet',columns=COLS) for k in ('Train','Validation')]).sort_values(['date_enc','Stk_enc'])
    groups=dict(list(g.groupby('date_enc')))
    z=np.array([describe(g,rel) for _,g in groups.items()])
    ref=csv('Results/V234/history.csv')
    np.testing.assert_allclose(z[:249,:6],ref.values[:,:6],rtol=0,atol=1.e-10)
    np.testing.assert_allclose(z[:249,7],ref.degree,rtol=0,atol=1.e-10)
    e=csv('Results/V228/analyst.csv')
    np.testing.assert_allclose(z[:,6],e.change*np.sign(e.late),rtol=0,atol=1.e-9)
    np.testing.assert_allclose(z[:,8],csv('Results/V230/factors.csv')['size'],rtol=0,atol=1.e-10)
    pd.DataFrame(z[:249],columns=KEYS).to_csv(D/'history.csv',index=False,float_format='%.17g')
    cfg=read('Results/V220/freeze.json')
    meta=read('Results/V122/manifest.json')
    assert sha(base)==meta['submission']['sha256'] and cfg['aux']==meta['probability_mapping']
    methods=dict(V216=cfg['methods']['smooth_X']);refs={}
    for k,(v,key,file) in spec.items():
        table=csv('Results/V227/direction.csv').query("how=='stock'") if k=='net' else csv('Results/V230/summary.csv')
        r=table.set_index('name').loc[key]
        methods[k]=dict(intercept=r.intercept,slope=r.slope,file=file)
        refs[k]=csv('Results/'+v+'/windows.csv',index_col=0).loc[key]
    refs['V216']=csv('Results/V230/windows.csv',index_col=0).loc['V216']
    out=[]
    for tag in TAGS:
        d,y,_,_,_,m,_=pred(*data[:4],tag)
        with np.load('outputs/v21/'+tag+'.npz') as f:v=f['V19'][np.isin(f['date'],d)]
        u=v-pd.Series(v).groupby(d).transform('mean').values+m
        last=99 if tag=='frozen' else d.min()-1
        buf={k:[] for k in methods}
        for day in np.unique(d):
            a=scores(groups[day],u[d==day],z[day],z[:last])
            for k in methods:buf[k].append(a[k])
        for k in methods:
            c=methods[k];p=expit(c['slope']*np.concatenate(buf[k])+c['intercept'])
            val=roc_auc_score(y,p);err=val-refs[k][tag]
            assert abs(err)<1.e-11,(k,tag,err)
            out.append(dict(model=k,tag=tag,auc=val,error=err,brier=np.mean((p-y)**2)))
    r=pd.DataFrame(out);r.to_csv(D/'replay.csv',index=False)
    print(r.query("tag=='validation'").to_string(index=False),flush=True)
    paths=[Path(__file__),base,Path('Results/V122/manifest.json')]+[Path('SourceCode')/(k+'.py') for k in ('features_v14','price_v14','candle_range','score_day_v216','final_market','manual_v174')]+[D/k for k in ('decision.md','history.csv','replay.csv')]
    save(D/'freeze.json',dict(time=stamp(),train=[0,249],reference=[0,48],spread=[0,248],mapping=[100,248],methods=methods,aux=cfg['aux'],hashes={str(p):sha(p) for p in paths}))
def export():
    cfg=read(D/'freeze.json')
    assert all(sha(Path(k))==v for k,v in cfg['hashes'].items())
    p=infer(Path('.'),csv(base),cfg,csv(D/'history.csv').values,cfg['methods'],True)
    t=pd.read_csv('Submission_sample.csv')
    for split in ['Train','Validation']:
        assert not t.sample_id.isin(pd.read_parquet(split+'.parquet',columns=['sample_id']).sample_id).any()
    raw={};orders={}
    for k,v in p.items():
        raw[k]=v.to_csv(index=False,float_format='%.17g',lineterminator='\n').encode()
        assert v.equals(csv(io.BytesIO(raw[k]))) and v.sample_id.equals(t.sample_id)
        orders[k]=rankdata(v.label)
    orig=Path('Results/V220/Submission_V216_smooth_X.csv')
    np.testing.assert_allclose(p['V216'].label,csv(orig).label,rtol=0,atol=1.e-13)
    print('V216 byte replay',raw['V216']==orig.read_bytes(),flush=True)
    for x,y in combinations(p,2):assert not np.array_equal(orders[x],orders[y])
    count=0
    for f in list(Path('Results').rglob('Submission*.csv'))+list(Path('.').glob('Submission*.csv')):
        if f.name=='Submission_sample.csv':continue
        z=csv(f)
        if list(z)!=list(t) or len(z)!=len(t) or not z.sample_id.is_unique:continue
        a=z.set_index('sample_id').label.reindex(t.sample_id).values
        if not np.isfinite(a).all():continue
        o=rankdata(a);count+=1
        for k in spec:assert not np.array_equal(orders[k],o) and not np.allclose(a,p[k].label,atol=1.e-10,rtol=0),f
    out={}
    for k,(_,_,file) in spec.items():
        path=D/file
        with path.open('xb') as f:f.write(raw[k])
        out[file]=sha(path)
    save(D/'manifest.json',dict(time=stamp(),lock=sha(D/'freeze.json'),files=out,rows=len(t),previous=count,V216_replay=raw['V216']==orig.read_bytes()))
    print(out)
if __name__=='__main__':
    with threadpool_limits(1):{'freeze':freeze,'export':export}[sys.argv[1]]()

