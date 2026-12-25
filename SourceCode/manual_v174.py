"""Daily rank dependence. Export is a separate, single-use step after locking."""
import sys,hashlib,json,io
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.special import expit
from sklearn.metrics import roc_auc_score
D=Path('Results/V174')
COLS=['date_enc','sample_id','feature013','feature011']
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(f,x):
    with f.open('xb') as a:a.write(json.dumps(x,ensure_ascii=False,indent=2).encode())
def stamp():return datetime.now().astimezone().isoformat()
def rank(x):return (rankdata(x)-.5)/len(x)-.5
def stat(g):
    assert 'label' not in g and g.date_enc.nunique()==1
    return np.corrcoef(rank(g.feature013)**2,rank(g.feature011))[0,1]
def calc(g):
    a=pd.Series({d:stat(x[COLS]) for d,x in g.groupby('date_enc')})
    assert np.isfinite(a).all()
    return a
def freeze():
    g=pd.concat([pd.read_parquet(k+'.parquet',columns=COLS+['label']) for k in ['Train','Validation']])
    s=calc(g)
    assert s.index.tolist()==list(range(275))
    mu=s.iloc[:250].mean();sd=s.iloc[:250].std()
    a=[]
    for k,l,h,ref in [(85,90,119,.515410),(120,125,179,.519769),(180,190,249,.539510),(250,250,274,.661651)]:
        sub=g[g.date_enc.between(l,h)]
        z=(s.iloc[:k].mean()-s)/s.iloc[:k].std()
        v=z.loc[sub.date_enc].to_numpy()
        raw=roc_auc_score(sub.label,expit(v/4))
        orig=roc_auc_score(sub.label,v.clip(-4,4))
        assert abs(orig-ref)<5.01e-7
        assert abs(raw-(ref if l<250 else .680871))<5.01e-7
        a.append(dict(start=l,end=h,original=orig,continuous=raw))
    print(a);pd.DataFrame(a).to_csv(D/'replay.csv',index=False)
    s.rename('S').to_csv(D/'history.csv',index_label='date_enc')
    freeze_files(D,'Submission_V174_turnover_rank.csv',[Path(__file__),D/'protocol.md',D/'history.csv',D/'replay.csv'],dict(mu=mu,sd=sd,model='sigmoid((mu-S)/(4 sd))'))
def freeze_files(folder,name,files,info):
    save(folder/'freeze.json',dict(time=stamp(),file=name,train=[0,249],method=info,hashes={str(f):sha(f) for f in files}))
def check(folder):
    z=json.loads((folder/'freeze.json').read_text('utf8'))
    assert not (folder/z['file']).exists()
    for f,h in z['hashes'].items():assert sha(Path(f))==h
    return z
def export_daily(folder,policy,g,scores):
    template=pd.read_csv('Submission_sample.csv')
    ids=pd.read_parquet('Train.parquet',columns=['sample_id']).sample_id
    assert not g.sample_id.isin(ids).any() and g.sample_id.is_unique
    assert sorted(g.date_enc.unique())==list(range(275,293)) and 'label' not in g
    assert template.sample_id.is_unique and len(g)==len(template)==57138 and set(g.sample_id)==set(template.sample_id)
    out=template.copy()
    out.label=pd.Series(g.date_enc.map(scores).to_numpy(),index=g.sample_id).loc[out.sample_id].to_numpy()
    csv=out.to_csv(index=False,float_format='%.16g',lineterminator='\n').encode()
    v=pd.read_csv(io.BytesIO(csv),float_precision='round_trip')
    assert list(v)==['sample_id','label'] and v.sample_id.equals(template.sample_id)
    assert v.label.between(0,1,inclusive='neither').all() and v.label.nunique()==18
    np.testing.assert_allclose(v.set_index('sample_id').label.loc[g.sample_id],g.date_enc.map(scores),rtol=1e-14,atol=0)
    prev=[];order=rankdata(v.label)
    for old in list(Path('Results').rglob('Submission*.csv'))+list(Path('.').glob('Submission*.csv')):
        if old.name=='Submission_sample.csv':continue
        t=pd.read_csv(old)
        if list(t)!=list(v) or len(t)!=len(v) or not t.sample_id.is_unique:continue
        y=t.set_index('sample_id').label.reindex(template.sample_id).to_numpy()
        if not np.isfinite(y).all():continue
        assert not np.array_equal(rankdata(y),order) and not np.allclose(y,v.label,atol=1e-10,rtol=0),old
        prev.append(old.name)
    assert any('V172' in s for s in prev)
    file=folder/policy['file']
    with file.open('xb') as f:f.write(csv)
    meta=dict(time=stamp(),file=file.name,sha256=sha(file),rows=len(v),probability=True,template=True,unique=True,distinct=len(prev),lock=sha(folder/'freeze.json'))
    print(meta);save(folder/'manifest.json',dict(**meta,checked=prev))
def export():
    z=check(D);m=z['method']
    g=pd.read_parquet('Test.parquet',columns=COLS)
    scores=expit((m['mu']-calc(g))/(4*m['sd']))
    export_daily(D,z,g,scores)
if __name__=='__main__':{'freeze':freeze,'export':export}[sys.argv[1]]()
