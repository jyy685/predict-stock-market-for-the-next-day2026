"""Export one locked market-only submission. No network or upload."""
import hashlib,json,sys
from datetime import datetime
from pathlib import Path
from io import BytesIO
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.special import expit
from threadpoolctl import threadpool_limits
from frozen_v162 import daily,price,predict,read,OUT
FILE='Submission_V162_market_state_close.csv'
def digest(b):return hashlib.sha256(b).hexdigest()
def write_once(path,b):
    if path.exists():assert digest(path.read_bytes())==digest(b)
    else:
        with path.open('xb') as fp:fp.write(b)
def hashfiles():
    return {str(p):digest(p.read_bytes()) for p in [OUT/'train_features.csv',OUT/'replay.csv',Path('SourceCode/frozen_v162.py'),
        Path('SourceCode/export_v162.py'),Path('SourceCode/price_v14.py'),Path('SourceCode/features_v14.py'),
        Path('SourceCode/ties_v154.py'),Path('SourceCode/diagnose_v156.py'),Path('Results/V161/review.csv')]}
def freeze():
    r=read('Results/V161/review.csv').loc['one.close']
    assert bool(r.pass_all)
    v=read(OUT/'final_stress.csv').loc['one.close']
    assert v.min_block>0 and v.min_day>0
    meta=dict(locked=datetime.now().astimezone().isoformat(),candidate='one.close',fit=[0,249],
        limit=1,filename=FILE,probability_map='expit(score)',hashes=hashfiles(),
        base_public=.65173,uniform_delta=r.diff_uniform18,stress_delta=r.d18,
        note='Exploratory. Historical scenarios do not predict a score. No leaderboard fitting.')
    write_once(OUT/'freeze.json',json.dumps(meta,indent=2).encode())
def export():
    policy=json.loads((OUT/'freeze.json').read_text())
    assert policy['candidate']=='one.close' and policy['hashes']==hashfiles()
    tr=read(OUT/'train_features.csv')
    assert tr.index.tolist()==list(range(250))
    trainids=pd.read_parquet('Train.parquet',columns=['sample_id'])
    assert len(trainids)==794935
    raw=price.raw('Test')
    assert raw.sample_id.is_unique and len(raw)==57138 and not raw.sample_id.isin(trainids.sample_id).any()
    assert sorted(raw.date_enc.unique())==list(range(275,293))
    # Each score is generated without looking at any other inference day.
    pieces=[]
    for d,g in raw.groupby('date_enc'):
        one=daily(g)
        value=expit(predict(tr,one).iloc[0])
        pieces.append(pd.DataFrame({'sample_id':g.sample_id,'label':value}))
    s=pd.concat(pieces)
    sample=pd.read_csv('Submission_sample.csv')
    assert list(sample)==['sample_id','label'] and len(sample)==len(raw)
    out=sample[['sample_id']].merge(s,validate='one_to_one',how='left',sort=False)
    b=out.to_csv(index=False,lineterminator='\n',float_format='%.17g').encode()
    chk=pd.read_csv(BytesIO(b),float_precision='round_trip')
    assert chk.sample_id.is_unique and chk.sample_id.equals(sample.sample_id) and len(chk)==57138
    scores=chk.label.to_numpy()
    assert np.isfinite(scores).all() and ((scores>0)&(scores<1)).all()
    assert (chk.join(raw.set_index('sample_id').date_enc,on='sample_id').groupby('date_enc').label.nunique()==1).all()
    assert chk.label.nunique()>=2
    ranked=rankdata(scores)
    seen=[]
    old=set(Path('Results').rglob('*.csv'))|set(Path('.').glob('*.csv'))
    for file in sorted(old):
        if file.name in [FILE,'Submission_sample.csv'] or file.stat().st_size<250000:continue
        with file.open('rb') as handle:
            if handle.readline().decode('utf-8-sig',errors='ignore').strip()!='sample_id,label':continue
        a=pd.read_csv(file)
        if len(a)!=len(chk) or not a.sample_id.is_unique:continue
        y=a.set_index('sample_id').label.reindex(chk.sample_id).to_numpy()
        if not np.isfinite(y).all():continue
        assert digest(file.read_bytes())!=digest(b) and not np.allclose(y,scores,atol=1.e-10,rtol=0) and not np.array_equal(rankdata(y),ranked),file
        seen.append(str(file))
    assert any('V122' in i for i in seen)
    summary=dict(filename=FILE,sha256=digest(b),rows=len(chk),template_order=True,unique_ids=True,within_date_constant=True,
             probability_range_ok=True,train_rows=len(trainids),fit=[0,249],history_checked=len(seen))
    write_once(OUT/FILE,b)
    write_once(OUT/'manifest.json',json.dumps(dict(**summary,compared=seen),ensure_ascii=False,indent=2).encode())
    print(summary)
if __name__=='__main__':
    with threadpool_limits(1):
        if sys.argv[1:]==['freeze']:freeze()
        elif sys.argv[1:]==['export']:export()
        else:raise ValueError('choose freeze or export')

