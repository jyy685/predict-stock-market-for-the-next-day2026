"""Daily conditional rank sums. No outcome in make()."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from lattice_v143 import load,FIELDS,LAGS,auc,far,labels,read
D=Path('Results/V165')
E=Path('Results/V166')
def contrasts(x,y,groups):
    # Pool centered rank sums. Finite population variance, including ties.
    codes,grp=np.unique(groups,return_inverse=True)
    n=np.bincount(grp).astype(float)
    u=np.bincount(grp,y)
    pairs=u*(n-u)
    r=pd.DataFrame(x).groupby(grp).rank(method='average').to_numpy()-(n[grp,None]+1)*.5
    w=pairs/(n*np.maximum(n-1,1))
    v=w[grp]@(r*r)
    h=y@r
    return h/np.sqrt(np.maximum(v,1e-25)),2*h/max(pairs.sum(),1.),int(pairs.sum()),r,w
def day(g):
    assert 'label' not in g and g.date_enc.nunique()==1
    ok=g[FIELDS].ne(0).all(axis=1)&g.v_missing.eq(0)&g[LAGS].ge(0).all(axis=1)
    s=g[ok]
    assert len(s)>.90*len(g)
    x=s[LAGS].to_numpy(int)
    y=x[:,0]
    hist=x[:,1:]@np.array([1,2,4,8])
    past=x[:,1:].sum(1)
    a=s.v_range.to_numpy(float)
    c=(s.v_bounce.to_numpy(float)-s.v_pullback.to_numpy(float))/(a+1e-7)
    # The sign indicator uses the original up flag. Non-up includes flats.
    mat=np.column_stack([s.feature011,s.feature014,a,abs(s.v_ret),c,s.feature012])
    assert np.isfinite(mat).all() and 0<y.sum()<len(y)
    keys=['turn','liq','amp','mag','close','size']
    def bins(j,k):return ((rankdata(mat[:,j])-.5)*k/len(y)).astype(int)
    cap=bins(5,5)
    mag=bins(3,10)
    both=cap*10+mag
    plain=np.zeros_like(cap)
    out={}; tr={}
    audit=dict(rows=len(g),used=len(s),up=y.sum(),nonup=len(y)-sum(y),ties_turn=len(y)-len(np.unique(mat[:,0])),flat=int((mat[:,3]<1e-7).sum()))
    def put(d,tag,v,cols):
        d.update({tag+'.'+k:u for k,u in zip(cols,v)})
        d[tag+'.mean']=np.mean(v[:3])
    for k,groups in dict(raw=plain,size=cap,move=mag,match=both,prior=hist).items():
        z,b,p,r,w=contrasts(mat,y,groups)
        audit[k+'_pairs']=p
        put(out,k+'.z',z,keys);put(out,k+'.effect',b,keys)
        if k=='raw':
            cor=np.corrcoef(np.column_stack([r,y]).T)[-1,:-1]
            audit['rank_error']=np.max(abs(cor*np.sqrt(len(y)-1)-z))
            assert audit['rank_error']<1.e-9
    for key,t,eligible in [('lag',x[:,1],np.ones(len(y),bool)),('four',(past>2).astype(int),past!=2)]:
        def rate(m):return y[m].mean() if m.any() else .5
        lo=rate(eligible&(t==0));hi=rate(eligible&(t==1))
        tr[key+'.p0']=lo;tr[key+'.p1']=hi;tr[key+'.sum']=hi+lo-1;tr[key+'.diff']=hi-lo
        tr[key+'.flow']=(y[eligible]-t[eligible]).mean()
        for tag,h in [('plain',plain),('match',both)]:
            vals=[]
            for pos in [1,0]:
                ix=eligible&(y==pos)
                z,b,p,_,_=contrasts(mat[ix,:3],t[ix],h[ix])
                vals.append(z)
                audit[key+tag+str(pos)]=p
            up,down=vals
            for desc,v in [('up',up),('down',down),('sum',(up+down)/np.sqrt(2)),('diff',(up-down)/np.sqrt(2))]:
                put(tr,key+'.'+tag+'.'+desc,v,keys[:3])
    return out,tr,audit
def make(split):
    rows=[day(g) for _,g in load(split).groupby('date_enc')]
    idx=range(250) if split=='Train' else range(250,275)
    for f,root in zip(zip(*rows),[D,E,D]):
        a=pd.DataFrame(f,index=idx)
        a.index.name='date_enc'
        assert np.isfinite(a.to_numpy()).all()
        a.to_csv(root/(split+('_audit' if 'rows' in a else '_features')+'.csv'))
def select(root):
    f=read(root/'Train_features.csv')
    p,n=labels('Train').to_numpy(float).T
    a=f.to_numpy()
    dev=far(a[:49],p[:49],n[:49])
    signs=np.where(dev>=.5,1,-1)
    z=pd.DataFrame(dict(sign=signs,dev=dev),index=f.columns)
    keep={}
    if root==D:
        for group in ['raw','size','move','match','prior']:
            cols=[k for k in f if k.startswith(group+'.z.') and k.split('.')[-1]!='mean']
            for k in ['turn','liq','amp','mean']:keep[group+'.z.'+k]='primary'
            keep[(z.loc[cols,'dev']-.5).abs().idxmax()]='dev_best'
            keep[group+'.effect.turn']='magnitude'
    else:
        for g in ['lag','four']:
            for k in ['sum','diff','flow']:keep[g+'.'+k]='control'
            for block in ['plain','match']:
                for k in ['sum','diff']:keep[g+'.'+block+'.'+k+'.mean']='primary'
                cols=[k for k in f if k.startswith(g+'.'+block+'.')]
                keep[(z.loc[cols,'dev']-.5).abs().idxmax()]='dev_best'
    z['reason']=pd.Series(keep)
    z.dropna().to_csv(root/'lock.csv')
    for start in (50,100,150,200):
        sl=slice(start,start+50)
        z[str(start)]=auc(a[sl]*signs,p[sl],n[sl])
        z['positive'+str(start)]=auc(a[sl],p[sl],n[sl])
    z['main']=z[['100','150','200']].mean(1)
    z['drop']=z[['100','150','200']].apply(lambda s:s.nsmallest(2).mean(),axis=1)
    z['far']=far(a[50:]*signs,p[50:],n[50:])
    z['tail']=far(a[150:]*signs,p[150:],n[150:])
    z.to_csv(root/'train_screen.csv')
    print(root,len(z),len(keep),flush=True)
    print(z.dropna().nlargest(7,'main').round(4).to_string(columns=['sign','50','100','150','200','main','drop','far','tail']),flush=True)
def check():
    from itertools import combinations
    x=np.array([2,1,3,3,5,6,6,2,4])[:,None]
    g=np.repeat([0,1],[4,5])
    allh=[]
    for a in combinations(range(4),2):
        for b in combinations(range(4,9),3):
            y=np.zeros(9);y[list(a+b)]=1
            z,eff,p,r,w=contrasts(x,y,g)
            allh.append(z[0])
            nz,ne,*_=contrasts(x,1-y,g)
            np.testing.assert_allclose([z,eff],[-nz,-ne],atol=1.e-12)
    np.testing.assert_allclose([np.mean(allh),np.var(allh)],[0.,1.],atol=1.e-12)
if __name__=='__main__':
    with threadpool_limits(1):
        check()
        make('Train')
        for root in [D,E]:select(root)

