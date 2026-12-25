"""Checks, four locked comparisons and dated file manifest."""
from rolling_v237 import flips,holm,Path,pd,np,sys,threadpool_limits
from v242_dynamics import setup,window
import json,hashlib
D=Path('Results/V245')
def score(split):
    a=pd.read_csv('Results/V241/'+split+'_pred.csv').query("kind=='all'")
    table=[]
    for side in ['down','up']:
        g=a[a.side==side].set_index('day')
        p=pd.read_csv('Results/V241/'+split+'_null.csv')
        table.append(('241_'+side,g.gain,p[p.side==side].iloc[:,2:].mean().values))
    for j in [242,243]:
        g=pd.read_csv(f'Results/V{j}/'+split+'_pred.csv')
        z=pd.read_csv(f'Results/V{j}/'+split+'_null.csv',index_col=0)
        assert (g.fit_last==g.start-6).all()
        table.append((str(j),g.groupby('day').gain.mean(),z.mean().values))
    summary=[];folds=[]
    for k,g,sim in table:
        np.testing.assert_allclose(sim[0],g.mean(),atol=1.e-10)
        m=g.groupby((g.index//25)*25).mean()
        for i,v in m.items():folds.append(dict(name=k,start=i,gain=v))
        row=dict(name=k,n=g.count(),gain=g.mean(),wins=(m>0).sum(),min_drop_day=(g.sum()-g.max())/(g.count()-1),min_drop_3=(g.sum()-g.nlargest(3).sum())/(g.count()-3),p_null=(1+(sim[1:]>=sim[0]).sum())/100)
        if split=='Train':
            row['min_drop_fold']=min(g[(g.index//25)*25!=i].mean() for i in m.index)
            a=g.reindex(range(100,250)).fillna(0).values
            for size in [5,10,15]:row['p'+str(size)]=flips(a,size)
        summary.append(row)
    out=pd.DataFrame(summary)
    if split=='Train':
        for size in [5,10,15]:out['holm'+str(size)]=holm(out['p'+str(size)].values)
    out.to_csv(D/(split+'_main.csv'),index=False)
    pd.DataFrame(folds).to_csv(D/(split+'_folds.csv'),index=False)
    print(out.round(8).to_string(index=False))
def test():
    f,t=setup('Train')
    for start in range(100,250,25):
        x=window(f,t,start,False)
        y=t.copy()
        y.loc[start-5:,['target','O','S','A','B']]=1.
        g={k:v.copy() for k,v in f.items()}
        for a in g.values():a[start+1:]=77
        y.loc[start+1:,'state']='weak'
        for result,i in [(window(f,y.assign(state=t.state),start,False),False),(window(g,y,start,False),True)]:
            for k in [0,2]:
                fields=['static','dynamic']
                a,b=[z[k].loc[[start],fields] if i else z[k][fields] for z in [x,result]]
                np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-12)
def lock(split):
    files=[Path('SourceCode')/s for s in ['v241_resist.py','v242_dynamics.py','v244_event.py','v245_pairs.py','v245_checks.py']]
    for i in range(241,246):
        root=Path('Results/V'+str(i))
        files+=list(root.glob('Train_*.csv'))+list(root.glob('*plan.md'))+list(root.glob('protocol.md'))
    check={f.as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    p=D/'locked.json'
    if p.exists():assert check==json.loads(p.read_text())
    else:
        assert split=='Train' and not any(x for i in range(241,246) for x in Path('Results/V'+str(i)).glob('Validation_*'))
        assert (D/'Train_summary.csv').exists()
        p.write_text(json.dumps(check,indent=2))
    print('Train lock verified:',len(check))
if __name__=='__main__':
    split=sys.argv[1];assert split in ['Train','Validation']
    with threadpool_limits(1):
        test();score(split);lock(split)
