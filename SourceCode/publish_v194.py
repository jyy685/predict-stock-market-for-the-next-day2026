"""Independent replay and single-use local inference for V194. No network calls."""
from manual_v174 import pd,np,Path,sys,json,io,rank,expit,sha,save,stamp,freeze_files,check,roc_auc_score,rankdata
from scipy.special import logit
from threadpoolctl import threadpool_limits
D=Path('Results/V194');P=Path('Results/V188')
name='Submission_V194_asymmetric_stock.csv'
source=next(Path('Results/V122').glob('Submission_V122*.csv'))
stock=P/'Submission_V188_market_stock_order.csv'
def read(f):return json.loads(f.read_text('utf-8-sig'))
def replay():
    # Second implementation using raw rows in stock-code order and independent ranks.
    raw=pd.concat([pd.read_parquet(k+'.parquet',columns=['date_enc','Stk_enc','feature013','feature011','label','up_lag0']) for k in ('Train','Validation')]).sort_values(['date_enc','Stk_enc'])
    def market(g):
        a=(g.feature013.rank()-.5)/len(g)-.5
        return -a.pow(2).corr(g.feature011.rank())
    x=raw.groupby('date_enc')[['feature013','feature011']].apply(market)
    b=raw.loc[raw.up_lag0>=0].groupby('date_enc').up_lag0.mean()
    s=pd.concat([pd.read_csv('Results/V'+v+'/features.csv',index_col=0).mean4 for v in ['109','115']])
    ref=pd.read_csv(D/'windows.csv').query("name=='mean122'").set_index('tag')
    legacy=pd.read_csv('Results/V122/compare.csv').query("name=='only_tail'").set_index('key')
    rows=[]
    for tag,r in ref.iterrows():
        with np.load('outputs/v21/'+tag+'.npz') as f:d,y,v=[f[k] for k in ['date','label','V19']]
        train=98 if tag=='frozen' else int(d.min())-2
        cut=s.loc[:train].values
        z={i:.30*((sum(cut<s[i])+sum(cut<=s[i])+1)/(len(cut)+1)-1) if b[i]<.2 or b[i]>.8 else 0. for i in np.unique(d)}
        pred=v+pd.Series(d).map(z).values
        if tag in legacy.index:assert abs(roc_auc_score(y,pred)-legacy.loc[tag,'auc'])<1e-12
        if tag=='frozen':
            k=d>=175;pred,d,y=pred[k],d[k],y[k]
        t=raw[raw.date_enc.isin(d)]
        np.testing.assert_array_equal(t.label,y)
        np.testing.assert_array_equal(t.date_enc,d)
        g=pd.Series(pred).groupby(d)
        n=g.transform('size').values
        a=(g.rank().values-(n+1)/2)/n
        m=np.tanh(g.transform('mean').values)
        p=x.loc[d].values+a*(2+np.sign(a)*2*m)/np.sqrt(n-1)
        z=roc_auc_score(y,p)
        assert abs(z-r.ref-r.gain)<1e-12
        rows.append(dict(tag=tag,ref=r.ref,auc=z,gain=z-r.ref))
    t=pd.DataFrame(rows);t.to_csv(D/'audit.csv',index=False)
    print(t.round(7).to_string(index=False))
    print('mean',t.auc.iloc[:3].mean())
def freeze():
    meta=read(source.parent/'manifest.json')
    assert meta['train']==[0,249] and meta['submission']['sha256']==sha(source)
    assert read(P/'manifest.json')['sha256']==sha(stock)
    v=read(P/'freeze.json')
    assert v['train']==[0,249]
    cfg=dict(k=2,market='V174',m='tanh(mean(raw_122))',rank='V188',mapping=meta['probability_mapping'],center=v['method'])
    files=[Path(__file__),Path('SourceCode/manual_v174.py'),Path('SourceCode/confidence_v191.py'),Path('SourceCode/asymmetric_v194.py'),Path('SourceCode/stress_v195.py'),D/'audit.csv',D/'protocol.md',D/'summary.csv',D/'windows.csv',Path('Results/V195/stress.csv'),source,stock,P/'freeze.json',source.parent/'manifest.json',P/'manifest.json',Path('Results/V193/protocol.md')]
    freeze_files(D,name,files,cfg)
    print('frozen',read(D/'freeze.json')['time'])
def export():
    f=check(D);m=f['method'];cfg=m['mapping'];c=m['center']
    t=pd.read_csv('Submission_sample.csv')
    assert list(t)==['sample_id','label'] and t.sample_id.is_unique and len(t)==57138
    a=pd.read_parquet('Test.parquet',columns=['sample_id','date_enc','feature013','feature011']).set_index('sample_id')
    assert a.index.is_unique and len(a)==len(t) and set(a.index)==set(t.sample_id)
    assert not a.index.isin(pd.read_parquet('Train.parquet',columns=['sample_id']).sample_id).any()
    assert sorted(a.date_enc.unique())==list(range(275,293))
    def get(file):
        p=pd.read_csv(file,float_precision='round_trip').set_index('sample_id')
        assert p.index.is_unique and set(p.index)==set(a.index)
        return p.label.loc[a.index]
    a['prev']=get(stock);a['aux']=(logit(get(source))-cfg['intercept'])/cfg['slope']
    assert np.isfinite(a.values).all()
    for day,g in a.groupby('date_enc'):
        n=len(g);r=rank(g.prev);x=-np.corrcoef(rank(g.feature013)**2,rank(g.feature011))[0,1]
        np.testing.assert_allclose(c['mu']+4*c['sd']*logit(g.prev),x+c['eps']*r,atol=1e-12,rtol=0)
        z=np.tanh(g.aux.mean())
        val=x+m['k']*(r+abs(r)*z)/np.sqrt(n-1)
        np.testing.assert_allclose(val,x+m['k']*np.where(r>=0,1+z,1-z)*r/np.sqrt(n-1),atol=1.e-14,rtol=0)
        a.loc[g.index,'new']=expit((val-c['mu'])/(4*c['sd']))
    t.label=a.new.loc[t.sample_id].values
    buf=t.to_csv(index=False,float_format='%.17g',lineterminator='\n').encode()
    b=pd.read_csv(io.BytesIO(buf),float_precision='round_trip')
    assert b.equals(t) and b.label.between(0,1,inclusive='neither').all()
    for day,g in a.groupby('date_enc'):
        np.testing.assert_array_equal(rankdata(g.prev),rankdata(g.new))
    checked=[];order=rankdata(b.label)
    for file in list(Path('Results').rglob('Submission*.csv'))+list(Path('.').glob('Submission*.csv')):
        if file.name=='Submission_sample.csv':continue
        h=pd.read_csv(file,float_precision='round_trip')
        if list(h)!=list(t) or len(h)!=len(t) or not h.sample_id.is_unique:continue
        v=h.set_index('sample_id').label.reindex(b.sample_id).values
        if not np.isfinite(v).all():continue
        assert not np.array_equal(rankdata(v),order) and not np.allclose(v,b.label,rtol=0,atol=1e-10),file
        checked.append(file.name)
    assert stock.name in checked
    with (D/name).open('xb') as o:o.write(buf)
    meta=dict(time=stamp(),file=name,rows=len(t),sha256=sha(D/name),within_order=True,unique=True,template=True,
              distinct=len(checked),lock=sha(D/'freeze.json'))
    save(D/'manifest.json',dict(**meta,checked=checked));print(meta)
if __name__=='__main__':
    with threadpool_limits(1):{'audit':replay,'freeze':freeze,'export':export}[sys.argv[1]]()
