"""Lock all eligible models together before single-date inference. No browser or upload code."""
from manual_v174 import Path,pd,np,sys,io,sha,save,stamp,expit,json,rankdata
from scipy.special import logit
from day_v234 import describe,daily,pq,INPUTS,threadpool_limits,D
from itertools import combinations
F=Path('Results/V122');source=next(F.glob('Submission_V122*.csv'))
files={'wave':'Submission_V233_wave.csv','zero_trio':'Submission_V233_zero_trio.csv','V230':'Submission_V230_half_degree.csv'}
def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def freeze():
    meta=read(F/'manifest.json')
    assert meta['train']==[0,249] and sha(source)==meta['submission']['sha256']
    paths=[Path(__file__),F/'manifest.json',source]+[D/k for k in ['history.csv','decision.md','replay.csv']]
    paths+=[Path('SourceCode')/(k+'.py') for k in ['day_v234','features_v14','price_v14','candle_range','event_v96','score_day_v216','manual_v174','groups_v231','lead_v232','eval_v233']]
    paths+=[Path('Results/V233')/k for k in ['mapping.csv','windows.csv','lock.md','stress.csv','summary.csv']]+[Path('Results/V231/protocol.md')]
    t=pd.read_csv(D/'replay.csv')
    assert len(t)==30 and t.error.abs().max()<1e-11
    cal=pd.read_csv('Results/V233/mapping.csv',float_precision='round_trip',index_col=0)
    cfg={k:dict(file=v,intercept=cal.at[k,'intercept'],slope=cal.at[k,'slope']) for k,v in files.items()}
    save(D/'freeze.json',dict(time=stamp(),train=[0,249],mapping_train=[100,248],history=[0,48],spread=[0,248],aux=meta['probability_mapping'],methods=cfg,hashes={str(f):sha(f) for f in paths}))
    print('locked',read(D/'freeze.json')['time'],flush=True)
def export():
    lock=read(D/'freeze.json')
    for f,h in lock['hashes'].items():assert sha(Path(f))==h
    assert not (D/'manifest.json').exists() and all(not (D/name).exists() for name in files.values())
    history=pd.read_csv(D/'history.csv',float_precision='round_trip').values
    assert history.shape==(249,10)
    t=pd.read_csv('Submission_sample.csv')
    a=pd.read_parquet('Test.parquet',columns=INPUTS).sort_values(['date_enc','Stk_enc']).set_index('sample_id',drop=False)
    assert list(t)==['sample_id','label'] and t.sample_id.is_unique and len(t)==len(a)==57138 and a.index.is_unique and set(t.sample_id)==set(a.index)
    assert sorted(a.date_enc.unique())==list(range(275,293))
    for split in ['Train','Validation']:
        assert not a.index.isin(pd.read_parquet(split+'.parquet',columns=['sample_id']).sample_id).any()
    src=pd.read_csv(source,float_precision='round_trip').set_index('sample_id')
    assert src.index.is_unique and set(a.index)==set(src.index)
    a['aux']=(logit(src.label)-lock['aux']['intercept'])/lock['aux']['slope']
    assert np.isfinite(a.values).all()
    rel=pq.ParquetFile('Relation.parquet',read_dictionary=['relation'])
    rng=np.random.default_rng(234)
    for _,g in a.groupby('date_enc'):
        u=g.aux.values;z=describe(g,rel)
        pred=daily(g,u,z,history)
        j=rng.permutation(len(g));g2=g.iloc[j]
        alt=daily(g2,u[j],describe(g2,rel),history)
        for key,p in pred.items():
            np.testing.assert_allclose(p[j],alt[key],rtol=0,atol=1e-11)
            cfg=lock['methods'][key];assert cfg['slope']>0
            prob=expit(p*cfg['slope']+cfg['intercept'])
            np.testing.assert_array_equal(rankdata(prob),rankdata(u))
            a.loc[g.index,key]=prob
    bufs={};orders={};seen=[]
    for key in files:
        v=t.copy();v.label=a[key].loc[t.sample_id].values
        raw=v.to_csv(index=False,float_format='%.17g',lineterminator='\n').encode()
        p=pd.read_csv(io.BytesIO(raw),float_precision='round_trip')
        assert p.equals(v) and p.label.between(0,1,inclusive='neither').all() and p.sample_id.equals(t.sample_id)
        bufs[key]=raw;orders[key]=rankdata(p.label)
    for x,y in combinations(files,2):assert not np.array_equal(orders[x],orders[y])
    for f in list(Path('Results').rglob('Submission*.csv'))+list(Path('.').glob('Submission*.csv')):
        if f.name=='Submission_sample.csv':continue
        p=pd.read_csv(f,float_precision='round_trip')
        if list(p)!=list(t) or len(p)!=len(t) or not p.sample_id.is_unique:continue
        v=p.set_index('sample_id').label.reindex(t.sample_id).values
        if not np.isfinite(v).all():continue
        o=rankdata(v)
        for key in files:
            assert not np.array_equal(orders[key],o) and not np.allclose(v,a[key].loc[t.sample_id].values,rtol=0,atol=1e-10),f
        seen.append(f.name)
    assert {'Submission_V216_smooth_X.csv','Submission_V223_wing.csv'}.issubset(seen)
    out=dict(time=stamp(),lock=sha(D/'freeze.json'),rows=len(t),template=True,within_order=True,probability=True,unique_ids=True,distinct=len(seen),files={})
    for key,name in files.items():
        assert lock['methods'][key]['file']==name
        with (D/name).open('xb') as f:f.write(bufs[key])
        out['files'][name]=sha(D/name)
    print(out);save(D/'manifest.json',dict(**out,checked=seen))
if __name__=='__main__':
    with threadpool_limits(1):{'freeze':freeze,'export':export}[sys.argv[1]]()
