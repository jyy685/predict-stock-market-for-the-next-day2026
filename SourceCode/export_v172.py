"""Local freeze and then one inference. Does not submit to any website."""
import hashlib,json,sys
from datetime import datetime
from scipy.stats import rankdata
from frozen_v172 import *
BASE=Path('Results/V122/Submission_V122_tail_sync.csv')
META=BASE.parent/'manifest.json'
FILE='Submission_V172_mirror_residual.csv'
LOCK=ROOT/'freeze.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,z):
    with p.open('xb') as f:f.write(json.dumps(z,ensure_ascii=False,indent=2).encode())
def freeze():
    assert not LOCK.exists()
    a=read(ROOT/'replay.csv')
    assert (a.loc[a.index!='early','gain']>0).all()
    assert (read(ROOT/'omission.csv').filter(like='without',axis=0).gain>0).all()
    u=read(ROOT/'permutations.csv').avg
    assert (u.iloc[1:]>=u.iloc[0]).sum()<10
    assert read('Results/V171/stress.csv').loc['mirror.mixed','positive']==9
    assert sha(BASE)==json.loads(META.read_text('utf-8-sig'))['submission']['sha256']
    files=[BASE,META,ROOT/'train_features.csv',ROOT/'replay.csv',ROOT/'omission.csv',ROOT/'permutations.csv',
           Path('Results/V171/stress.csv'),Path('Results/V169/lock.csv')]
    files.extend(Path('SourceCode')/(k+'.py') for k in ['mirror_v169','frozen_v172','export_v172','features_v14','price_v14'])
    save(LOCK,dict(locked=datetime.now().astimezone().isoformat(),method='V171 mirror.mixed',file=FILE,
        signs=[-1,1,-1],slope=.15,bounds=[.2,.8],fit=[0,249],limit=1,hashes={p.as_posix():sha(p) for p in files}))
def export():
    policy=json.loads(LOCK.read_text('utf8'))
    assert not (ROOT/FILE).exists() and policy['file']==FILE
    for k,v in policy['hashes'].items():assert sha(Path(k))==v
    tr=read(ROOT/'train_features.csv')
    assert tr.index.tolist()==list(range(250)) and list(tr)==['end','body','eff','b']
    meta=json.loads(META.read_text('utf-8-sig'))
    slope=meta['probability_mapping']['slope']
    assert slope>0 and meta['train']==[0,249]
    template=pd.read_csv('Submission_sample.csv')
    prior=pd.read_csv(BASE,float_precision='round_trip')
    assert prior.sample_id.equals(template.sample_id) and prior.sample_id.is_unique and len(prior)==57138
    raw=price.raw('Test')
    train=pd.read_parquet('Train.parquet',columns=['sample_id'])
    assert len(train)==794935 and not raw.sample_id.isin(train.sample_id).any()
    assert raw.date_enc.unique().tolist()==list(range(275,293))
    assert raw.sample_id.is_unique and len(raw)==len(prior) and set(raw.sample_id)==set(prior.sample_id)
    base=prior.set_index('sample_id').label.loc[raw.sample_id].to_numpy()
    shifts=[];ranks=[]
    for d,g in raw.groupby('date_enc'):
        x=features(g)
        shifts.extend([adjust(tr,x).iloc[0]]*len(g))
        ranks.append(g.index.to_numpy())
    s=np.array(shifts)
    assert abs(s).max()<=.15 and np.isfinite(s).all()
    # The published base is already calibrated, so only the slope multiplies the increment.
    p=expit(logit(base)+slope*s)
    assert np.isfinite(p).all() and np.all((p>0)&(p<1))
    out=template.copy()
    out.label=pd.Series(p,index=raw.sample_id).loc[template.sample_id].to_numpy()
    from io import BytesIO
    b=out.to_csv(index=False,float_format='%.15f',lineterminator='\n').encode()
    tab=pd.read_csv(BytesIO(b),float_precision='round_trip')
    assert tab.columns.tolist()==['sample_id','label'] and tab.sample_id.equals(template.sample_id)
    score=tab.label.to_numpy()
    assert np.isfinite(score).all() and np.all((score>0)&(score<1))
    check=tab.set_index('sample_id').label.loc[raw.sample_id].to_numpy()
    for ix in ranks:
        np.testing.assert_array_equal(rankdata(check[ix]),rankdata(base[ix]))
    seen=[];order=rankdata(score)
    for old in list(Path('Results').rglob('Submission*.csv'))+list(Path('.').glob('Submission*.csv')):
        if old.name=='Submission_sample.csv':continue
        other=pd.read_csv(old)
        if other.columns.tolist()!=list(tab) or len(other)!=len(tab) or not other.sample_id.is_unique:continue
        y=other.set_index('sample_id').label.reindex(template.sample_id).to_numpy()
        if not np.isfinite(y).all():continue
        assert not np.allclose(y,score,rtol=0,atol=1.e-10) and not np.array_equal(rankdata(y),order),old
        seen.append(str(old))
    assert str(BASE) in seen
    with (ROOT/FILE).open('xb') as stream:stream.write(b)
    summary=dict(file=FILE,sha256=sha(ROOT/FILE),rows=len(tab),template=True,unique=True,probability=True,
        rank_preserved=True,distinct=len(seen),locked=sha(LOCK))
    save(ROOT/'manifest.json',dict(**summary,compared=seen))
    print(summary)
if __name__=='__main__':
    with threadpool_limits(1):
        {'freeze':freeze,'export':export}[sys.argv[1]]()

