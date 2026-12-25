"""Train-only implementation checks and manifest. Avoid replacing a prior lock."""
from rolling_v237 import *
from transitions_v236 import relation,pq,PAIRS,GROUP
import hashlib,json
base=Path('Results/V240')
def checks():
    z=pd.read_parquet('Train.parquet',columns=['Stk_enc','date_enc','label','up_lag0','up_lag1'])
    b=z.merge(z.assign(date_enc=z.date_enc+1),on=['date_enc','Stk_enc'],validate='1:1')
    assert (b.label_y==b.up_lag0_x).all() and (b.up_lag0_y==b.up_lag1_x).all()
    f,y=problem(False)
    ref=folds(f,y,False)
    for start in range(100,250,25):
        t=y.copy();t.loc[start-5:,'target']=1.-t.loc[start-5:,'target']
        a=folds(f,t,False)
        assert (a.loc[:start+24,SETS]==ref.loc[:start+24,SETS]).all().all()
        g={k:v.copy() for k,v in f.items()}
        for v in g.values():v[start+1:]=31
        a=folds(g,y,False)
        assert (a.loc[:start,SETS]==ref.loc[:start,SETS]).all().all()
    nodes=pd.read_parquet(SRC/'Train_nodes.parquet')
    rel=pq.ParquetFile('Relation.parquet',read_dictionary=['relation'])
    def corr(x,y):return np.corrcoef(x,y)[0,1] if x.std()*y.std()>0 else 0.
    for day in (0,99,222,249):
        h=nodes[nodes.day==day];q=h.group.values
        u,v=next(relation(rel,day,pd.Index(h.id)))
        assert len(set(zip(np.minimum(u,v),np.maximum(u,v))))==len(u)
        a=h.path.values%2;c=h.path.values//2%2;e=h.path.values//4%2
        for k in range(4):
            mask=q==k
            np.testing.assert_allclose(corr(a[mask],c[mask]),f['T'][day,0,k*6],atol=1e-10)
        s=np.r_[u,v];t=np.r_[v,u]
        for i,(x,y0) in enumerate(PAIRS):
            m=(q[s]==x)&(q[t]==y0)
            for j,sign in enumerate([1,-1]):
                now=(c-a)==sign;prev=(e-c)==sign
                vals=[corr(now[s[m]],now[t[m]]),corr(prev[s[m]],now[t[m]]),corr(now[s[m]],prev[t[m]])]
                C,P,D=(f[k][day,0,i*2+j] for k in 'CPD')
                np.testing.assert_allclose(vals,[C,P+D,P-D],atol=1e-10)
    return dict(adjacent_matched=len(b),distinct_days=len(ref),future_perturbations=12,independent_correlations=4*(4+6*2*3))
def main():
    files=list(Path('SourceCode').glob('*_v23[6789].py'))+list(Path('SourceCode').glob('*_v240.py'))
    for n in range(236,241):
        root=Path('Results/V'+str(n))
        files+=list(root.glob('Train_*'))+list(root.glob('plan.md'))+list(root.glob('protocol.md'))
    files.append(Path('Results/V237/placebos.csv'))
    out=dict(checks=checks(),hashes={p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)})
    p=base/'lock.json'
    if p.exists():
        assert json.loads(p.read_text())==out
        print('Lock verified')
    else:
        assert not any(p for n in range(236,241) for p in Path('Results/V'+str(n)).glob('Validation_*'))
        p.write_text(json.dumps(out,indent=2))
    print(out['checks'],len(files))
if __name__=='__main__':
    with threadpool_limits(1):main()
