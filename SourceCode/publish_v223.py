"""Lock one fixed model before inference. No web actions. Run in project root."""
from manual_v174 import Path,pd,np,sys,io,sha,save,stamp,check,expit,json,rankdata
from scipy.special import logit
from replay_v223 import wing
from threadpoolctl import threadpool_limits
D=Path('Results/V223')
F=Path('Results/V122')
source=next(F.glob('Submission_V122*.csv'))
files={'wing':'Submission_V223_wing.csv'}
ref=Path('Results/V219/reference.csv')
def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def freeze():
    meta=read(F/'manifest.json')
    assert meta['train']==[0,249] and meta['submission']['sha256']==sha(source)
    paths=[Path(__file__),Path('SourceCode/eval_v223.py'),Path('SourceCode/replay_v223.py'),Path('SourceCode/states_v222.py'),Path('SourceCode/collisions_v221.py'),Path('SourceCode/manual_v174.py'),Path('SourceCode/score_day_v216.py'),
           ref,F/'manifest.json',source,Path('Results/V219/replay.csv')]+[D/k for k in ['reference.csv','replay.csv','mapping.csv','windows.csv','stress.csv','decision.md','protocol.md']]
    cal=pd.read_csv(D/'mapping.csv',float_precision='round_trip').set_index('name')
    info={name:dict(file=filename,intercept=cal.at[name,'intercept'],slope=cal.at[name,'slope']) for name,filename in files.items()}
    save(D/'freeze.json',dict(time=stamp(),train=[0,249],mapping_train=[100,248],history=[0,48],aux=meta['probability_mapping'],methods=info,hashes={str(f):sha(f) for f in paths}))
    print('locked',read(D/'freeze.json')['time'])
def export():
    lock=read(D/'freeze.json')
    for f,h in lock['hashes'].items():assert sha(Path(f))==h
    assert not (D/'manifest.json').exists() and all(not (D/name).exists() for name in files.values())
    h=pd.read_csv(ref,float_precision='round_trip').values
    assert h.shape==(49,4)
    rho=pd.read_csv(D/'reference.csv',float_precision='round_trip').rho.values
    anchor=np.median(h[:,0])
    t=pd.read_csv('Submission_sample.csv')
    a=pd.read_parquet('Test.parquet',columns=['sample_id','date_enc','feature013','feature011']).set_index('sample_id')
    assert list(t)==['sample_id','label'] and t.sample_id.is_unique and len(t)==len(a)==57138 and a.index.is_unique and set(t.sample_id)==set(a.index)
    assert sorted(a.date_enc.unique())==list(range(275,293))
    for split in ['Train','Validation']:
        assert not a.index.isin(pd.read_parquet(split+'.parquet',columns=['sample_id']).sample_id).any()
    src=pd.read_csv(source,float_precision='round_trip').set_index('sample_id')
    assert src.index.is_unique and set(a.index)==set(src.index)
    a['aux']=(logit(src.label)-lock['aux']['intercept'])/lock['aux']['slope']
    assert np.isfinite(a.values).all()
    for _,g in a.groupby('date_enc'):
        c,tv,u=g.feature013,g.feature011,g.aux
        n=len(g)
        # Independent grouped reference for the submission.
        r=(c.rank()-.5)/n-.5
        v=(tv.rank()-.5)/n-.5
        X=-v.corr(r*r)
        w=1/g.groupby('feature013').feature013.transform('size')
        b=20*(2*c.rank()-1)//(2*n)
        e=w-w.groupby(b).transform('mean')
        s=np.sign(v);s-=s.mean()
        z=np.array([X,w.mean()+(s*w).mean(),(s*e).mean(),(v*e).mean()])
        x,H,A,C=np.sign(z-h).sum(axis=0)/50
        off=(2*((u.rank()-.5)/n-.5)+np.tanh(2*u.mean())+(H+A)/4)/np.sqrt(n-1)
        vals={'wing':wing(c,tv,u,h,rho)}
        pct=(.5+(rho<abs(r.corr(v))).sum()+.5*(rho==abs(r.corr(v))).sum())/50
        targets={'wing':(1-.5*pct)*(X-anchor)+off+(C-x)/(4*np.sqrt(n-1))}
        for key,p in vals.items():
            np.testing.assert_allclose(p,targets[key],rtol=0,atol=1e-12)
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
    assert len(orders)==1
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
    assert {'Submission_V216_smooth_X.csv','Submission_V220_scale50.csv'}.issubset(seen)
    out=dict(time=stamp(),lock=sha(D/'freeze.json'),rows=len(t),template=True,within_order=True,probability=True,unique_ids=True,distinct=len(seen),files={})
    for key,name in files.items():
        assert lock['methods'][key]['file']==name
        with (D/name).open('xb') as f:f.write(bufs[key])
        out['files'][name]=sha(D/name)
    print(out);save(D/'manifest.json',dict(**out,checked=seen))
if __name__=='__main__':
    with threadpool_limits(1):{'freeze':freeze,'export':export}[sys.argv[1]]()

