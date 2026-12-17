"""Local replay and frozen inference for V121 and V122, never uploads."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import expit
from threadpoolctl import threadpool_limits
import market_v121 as m
import price_v14 as p
import features_v14 as ft
import model_v14 as price
import grid_v19 as grid
import stock_v12 as stock
import joint_blend as jb
import market_export as ex
from snapshot_v109 import snapshot
from lags_v103 import inputs,N
COLS=price.BANDS['nongraph']+grid.TICK+grid.FLOW

def train():
    x=pd.read_parquet('outputs/v14/Train_features.parquet')
    z=pd.read_parquet('outputs/v19/Train_node.parquet')
    y=pd.read_parquet('Train.parquet',columns=ft.KEYS+['label'])
    for k in ft.KEYS: np.testing.assert_array_equal(x[k],z[k])
    a=pd.concat([x.reset_index(drop=True),z[grid.TICK+grid.FLOW].reset_index(drop=True)],axis=1)
    a=a.merge(y,on=ft.KEYS,validate='1:1').sort_values(['date_enc','Stk_enc']).reset_index(drop=True)
    assert len(a)==794935 and a.sample_id.is_unique and a.label.isin([0,1]).all()
    np.testing.assert_array_equal(a.date_enc.unique(),np.arange(250))
    assert np.isfinite(a[COLS]).all().all()
    return a

def data(raw):
    assert set(raw)==set(p.INPUTS)
    rel=pq.ParquetFile('Relation.parquet',read_dictionary=['relation'])
    nodes=[]
    dates=[]
    for t,g in raw.groupby('date_enc'):
        x,_=ft.snapshot(g)
        z,_=grid.snapshot(g)
        for col in ft.KEYS:
            np.testing.assert_array_equal(x[col],z[col])
            np.testing.assert_array_equal(g[col],x[col])
        v=pd.concat([x,z[grid.TICK+grid.FLOW]],axis=1)
        nodes.append(v)
        flags=['feature011','feature012']+['up_lag'+str(i) for i in range(5)]
        h=pd.concat([v,g[flags].reset_index(drop=True)],axis=1)
        d=snapshot(h,rel,t)
        r=rel.read_row_group(int(t),columns=['date_enc','Stk_enc1','Stk_enc2','relation'],use_threads=False)
        assert (r['date_enc'].to_numpy()==t).all()
        cat=r['relation'].combine_chunks()
        def links(layer):
            ok=cat.indices.to_numpy()==cat.dictionary.to_pylist().index(layer)
            return [r[j].to_numpy()[ok].astype(np.int64) for j in ('Stk_enc1','Stk_enc2')]
        a,b=links('industry')
        _,ind=connected_components(csr_matrix((np.ones(len(a)),(a,b)),shape=(N,N)),directed=False)
        n=np.bincount(ind)
        assert n@(n-1)==2*len(a)
        a,b=links('analyst')
        d['mean4']=inputs(h,{'k':a*N+b},ind,0,0)[0].mean()
        d['b']=g.up_lag0[g.up_lag0>=0].mean()
        dates.append(dict(date_enc=t,**{j:d[j] for j in m.USE}))
    f=pd.DataFrame(dates).set_index('date_enc')
    obs=pd.concat(nodes,ignore_index=True)
    assert np.isfinite(obs[COLS]).all().all() and np.isfinite(f).all().all()
    np.testing.assert_array_equal(obs.sample_id,raw.sample_id)
    return obs,f

def replay():
    t=train()
    past=t[t.date_enc<=98]
    obs=t[t.date_enc.between(100,149)]
    b=stock.reference(obs,100)[0]
    z=price.experts(past,obs.drop(columns='label'),100,COLS)
    score=price.mixed(b,z,obs.date_enc.to_numpy()-100)
    with np.load('outputs/v19/100.npz') as ar:
        np.testing.assert_array_equal(obs.label,ar['label'])
        np.testing.assert_allclose(score,ar['both'],rtol=0,atol=1e-9)
        print('V19 replay',np.max(abs(score-ar['both'])),flush=True)
    h=m.history()
    for split in ('Train','Validation'):
        r=p.raw(split)
        if split=='Train': r=r[r.date_enc.isin([100,150,200])]
        obs,f=data(r)
        if split=='Train':
            expected=t[t.date_enc.isin(f.index)]
            np.testing.assert_allclose(obs[COLS],expected[COLS],atol=1e-7,rtol=0)
        error=(f-h.loc[f.index]).abs().max()
        print(split,len(f),error,flush=True)
        assert error.max()<1e-7
        if split=='Validation':
            s=m.signals(h.loc[:248],f)
            np.testing.assert_allclose(s.joint,m.signals(h.loc[:248],h.loc[f.index]).joint,atol=1e-10)
if __name__=='__main__' and sys.argv[1:]==['replay']:
    with threadpool_limits(1,user_api='blas'): replay()


def export():
    from conditions_v122 import proposals
    from tempfile import TemporaryDirectory
    from scipy.stats import rankdata
    root=Path('Results')
    policy=json.loads((root/'V121/freeze.json').read_text(encoding='utf-8-sig'))
    meta=json.loads((root/'V12/manifest.json').read_text(encoding='utf-8-sig'))
    cal=meta['probability_mapping']
    old=json.loads(jb.RECORD.read_text(encoding='utf-8-sig'))
    assert old['candidate']=='v6c_trend' and cal['slope']>0
    assert all(old['calibration'][k]==cal[k] for k in cal)
    assert ex.sha256(jb.OUT/'Submission.csv')==meta['reference_sha256']
    assert [meta[k] for k in ('fit_first','fit_last','train_rows')]==[0,249,794935]
    past=train()
    h=m.history(False)
    raw=p.raw('Test')
    assert len(raw)==57138 and not raw.sample_id.isin(past.sample_id).any() and raw.sample_id.is_unique
    np.testing.assert_array_equal(raw.date_enc.unique(),np.arange(275,293))
    obs,f=data(raw)
    d=obs.date_enc.to_numpy()
    base=jb.from_csv(jb.OUT,cal).loc[obs.sample_id].to_numpy()
    stockscore=price.mixed(base,price.experts(past,obs,275,COLS),d-275)
    s=m.signals(h,f)
    pd.testing.assert_frame_equal(s,pd.concat([m.signals(h,f.loc[[i]]) for i in f.index]))
    models={'V121':m.scores(stockscore,d,s)[policy['V121']],
            'V122':proposals(stockscore,d,s,f)[policy['V122']]}
    seen={}
    for file in root.rglob('*.csv'):
        if file.stat().st_size<250000 or file.name in [i+'.csv' for i in policy['files'].values()]: continue
        with file.open('rb') as buf:
            if buf.readline().decode('utf-8-sig',errors='ignore').strip()!='sample_id,label': continue
        row=pd.read_csv(file)
        if len(row)==57138 and row.sample_id.is_unique:
            seen[str(file)]=row.set_index('sample_id').label.reindex(obs.sample_id).to_numpy()
    assert len(seen)>0
    for k,z in models.items():
        folder=root/k
        with TemporaryDirectory(dir=folder) as tmp:
            out=Path(tmp)/(policy['files'][k]+'.csv')
            rec=ex.write_submission(out,obs.sample_id,expit(cal['intercept']+cal['slope']*z))
            result=pd.read_csv(out)
            np.testing.assert_array_equal(result.sample_id,pd.read_csv('Submission_sample.csv').sample_id)
            v=result.set_index('sample_id').label.loc[obs.sample_id].to_numpy()
            assert np.isfinite(v).all() and v.min()>0 and v.max()<1
            for name,a in seen.items():
                assert not np.allclose(a,v,rtol=0,atol=1e-10) and not np.array_equal(rankdata(a),rankdata(v)),name
            print(k,len(seen),rec,flush=True)
            manifest=dict(method=policy[k],train=[0,249],rows=len(past),inference=[275,292],source=meta['reference_sha256'],
                probability_mapping=cal,submission=rec,min=float(v.min()),max=float(v.max()),compared=list(seen),
                freeze_sha256=ex.sha256(root/'V121/freeze.json'),params=stock.SETTINGS,cols=COLS)
            dest=folder/out.name
            if dest.exists(): assert ex.sha256(dest)==rec['sha256']
            else: dest.write_bytes(out.read_bytes())
            (folder/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
            seen[str(dest)]=v
if __name__=='__main__' and sys.argv[1:]==['export']:
    with threadpool_limits(1,user_api='blas'): export()

