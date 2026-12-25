"""Local audit/freeze/export. No network requests or automatic submission."""
from manual_v174 import Path,np,pd,expit,rank,sha,save,stamp,json,io,sys,rankdata,roc_auc_score,freeze_files,check
from modal_v187 import build,KEY,thinning
from scipy.special import logit
from threadpoolctl import threadpool_limits
from itertools import product
from scipy.stats import binom
H=Path('Results/V187');D=Path('Results/V188');E=Path('Results/V189')
S=Path('SourceCode')
EPS=1e-7
def old(i):
    folder=Path(f'Results/V{i}')
    meta=json.loads((folder/'manifest.json').read_text('utf-8-sig'))
    f=folder/meta['file']
    assert sha(f)==meta['sha256']
    return f
def audit():
    # Analytic reference for winning-count probability under thinning.
    for c in [np.array([11,10,2]),np.array([16,16,10]),np.array([7,16,16])]:
        w=np.zeros(len(c))
        for z in product(*[range(k+1) for k in c]):
            if sum(z):w[np.argmax(z)]+=np.prod(binom.pmf(z,c,.9))
        np.testing.assert_allclose(w/w.sum(),thinning(c,.9),atol=1e-9,rtol=0)
    m=pd.read_csv(H/'daily.csv',index_col=0,float_precision='round_trip')
    ref=pd.read_csv(D/'summary.csv',index_col=0)
    scores=pd.read_csv(H/'scores.csv',index_col=0)
    rows=[]
    for split,n in [('Train',250),('Validation',25)]:
        a=pd.read_parquet(split+'.parquet',columns=KEY+['label'])
        assert a.date_enc.nunique()==n
        b=[]
        for i,g in a.groupby('date_enc'):
            u,_=build(g[KEY],('thin90',))
            b.append(dict(day=i,**u))
        z=pd.DataFrame(b).set_index('day')
        for k in z:
            np.testing.assert_allclose(z[k],m.loc[z.index,k],rtol=0,atol=1e-13)
            for tag in (['100','150','200'] if split=='Train' else ['validation']):
                with np.load('outputs/v21/'+tag+'.npz') as f:
                    d,y,v=f['date'],f['label'],f['V19']
                rank0=pd.Series(v).groupby(d).transform(lambda r:rank(r.to_numpy())).to_numpy()
                sub=a[a.date_enc.isin(np.unique(d))]
                np.testing.assert_array_equal(sub.groupby('date_enc').label.sum().values,pd.Series(y).groupby(d).sum().values)
                base=sub.date_enc.map(z[k]).to_numpy()
                value=roc_auc_score(sub.label,base)
                assert abs(value-scores.loc[k,'val' if tag=='validation' else 'f'+tag])<1e-12
                t=z.loc[d,k].to_numpy()
                prob=expit((t+EPS*rank0-m[k].iloc[:250].mean())/(4*m[k].iloc[:250].std()))
                actual=roc_auc_score(y,prob)
                assert abs(actual-ref.loc[tag,k])<1e-12
                rows.append(dict(method=k,tag=tag,base=value,combined=actual,gain=actual-value))
    q=pd.DataFrame(rows)
    assert (q.gain>0).all() and (ref.worst_drop>0).all()
    q.to_csv(E/'audit.csv',index=False)
    print(q.round(6).to_string(index=False))
def freeze():
    files=[Path(__file__),S/'ties_v188.py',S/'modal_v187.py',S/'manual_v174.py',H/'protocol.md',H/'daily.csv',H/'scores.csv',D/'summary.csv',E/'audit.csv',old(174),old(172)]
    for i in [172,174]:
        f=Path(f'Results/V{i}')/'freeze.json'
        a=json.loads(f.read_text('utf8'))
        assert a.get('train',a.get('fit'))==[0,249]
        files.extend([f,f.parent/'manifest.json'])
    assert json.loads(Path('Results/V122/manifest.json').read_text('utf-8-sig'))['train']==[0,249]
    for folder,k,name in [(D,'V174','Submission_V188_market_stock_order.csv'),(E,'thin90','Submission_V189_modal_stock_order.csv')]:
        x=pd.read_csv(H/'daily.csv',index_col=0,float_precision='round_trip')[k].iloc[:250]
        assert x.index.tolist()==list(range(250))
        freeze_files(folder,name,files,dict(market=k,within='V172 centered ranks (V19 order)',eps=EPS,mu=x.mean(),sd=x.std()))
def export(dest):
    policy=check(dest);m=policy['method']
    sample=pd.read_csv('Submission_sample.csv')
    cols=KEY if dest==E else ['date_enc']
    raw=pd.read_parquet('Test.parquet',columns=cols+['sample_id']).reset_index(drop=True)
    assert raw.sample_id.is_unique and sample.sample_id.is_unique and len(raw)==len(sample)==57138
    assert set(raw.sample_id)==set(sample.sample_id)
    assert not raw.sample_id.isin(pd.read_parquet('Train.parquet',columns=['sample_id']).sample_id).any()
    assert sorted(raw.date_enc.unique())==list(range(275,293))
    def prior(i):return pd.read_csv(old(i),float_precision='round_trip').set_index('sample_id').label.loc[raw.sample_id].to_numpy()
    v=prior(172)
    base=prior(174) if dest==D else None
    output=np.empty(len(raw));primary=np.empty(len(raw))
    for i,g in raw.groupby('date_enc'):
        ix=g.index.to_numpy()
        if dest==D:
            assert np.ptp(base[ix])==0
            p0=logit(base[ix[0]])
        else:
            z,_=build(g[KEY],('thin90',))
            p0=(z['thin90']-m['mu'])/(4*m['sd'])
        output[ix]=expit(p0+m['eps']*rank(v[ix])/(4*m['sd']))
        primary[ix]=p0
    out=sample.copy()
    out.label=pd.Series(output,index=raw.sample_id).loc[sample.sample_id].to_numpy()
    data=out.to_csv(index=False,float_format='%.17g',lineterminator='\n').encode()
    t=pd.read_csv(io.BytesIO(data),float_precision='round_trip')
    assert list(t)==['sample_id','label'] and t.sample_id.equals(sample.sample_id) and t.label.between(0,1,inclusive='neither').all()
    checks=t.set_index('sample_id').label.loc[raw.sample_id].to_numpy()
    np.testing.assert_array_equal(output,checks)
    assert len(np.unique(primary))==18
    for i,g in raw.groupby('date_enc'):
        ix=g.index.to_numpy()
        np.testing.assert_array_equal(rankdata(checks[ix]),rankdata(v[ix]))
    # Output integrity only. Do not use Test scores to choose coefficients or calibrate.
    idx=np.argsort(primary,kind='stable');a=primary[idx];b=checks[idx]
    cut=np.r_[0,1+np.flatnonzero(np.diff(a))]
    assert np.all(np.maximum.reduceat(b,cut)[:-1]<np.minimum.reduceat(b,cut)[1:])
    prev=[];r=rankdata(t.label)
    for f in list(Path('Results').rglob('Submission*.csv'))+list(Path('.').glob('Submission*.csv')):
        if f.name=='Submission_sample.csv':continue
        other=pd.read_csv(f,float_precision='round_trip')
        if list(other)!=list(t) or len(other)!=len(t) or not other.sample_id.is_unique:continue
        o=other.set_index('sample_id').label.reindex(t.sample_id).to_numpy()
        if not np.isfinite(o).all():continue
        assert not np.array_equal(rankdata(o),r) and not np.allclose(o,t.label,atol=1e-10,rtol=0),f
        prev.append(f.name)
    assert old(174).name in prev and old(172).name in prev
    path=dest/policy['file']
    with path.open('xb') as f:f.write(data)
    meta=dict(time=stamp(),file=path.name,sha256=sha(path),rows=len(t),order=True,probability=True,stock_order=True,market_order=True,distinct=len(prev),freeze=sha(dest/'freeze.json'))
    save(dest/'manifest.json',dict(**meta,compared=prev));print(meta)
if __name__=='__main__':
    with threadpool_limits(1):{'audit':audit,'freeze':freeze,'188':lambda:export(D),'189':lambda:export(E)}[sys.argv[1]]()
