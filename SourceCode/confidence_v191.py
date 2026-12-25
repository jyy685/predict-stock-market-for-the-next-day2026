"""V191. Raw same-day reliability estimates and exact date-pair AUC."""
from manual_v174 import pd,np,rank,Path,roc_auc_score
from design_v129 import draw,njit
from threadpoolctl import threadpool_limits
D=Path('Results/V191')
KEY=['date_enc','feature013','feature011','feature012','feature014','up_lag0']
def one(g):
    assert set(g)==set(KEY) and g.date_enc.nunique()==1
    c,t,m,l,u=g[KEY[1:]].to_numpy(float).T
    assert np.isfinite(c+t+m+l+u).all() and np.isin(u,[-1,0,1]).all()
    r,v=rank(c),rank(t)
    def X(j):return -np.corrcoef(rank(c[j])**2,rank(t[j]))[0,1]
    x=X(slice(None))
    def disagreement(z):
        q=rank(z)
        return abs(X(q>0)-X(q<=0))
    ok=(u>=0)&(c!=0)&(t!=0)
    flat=c[ok&(u==0)].max()
    anchor=-np.corrcoef(rank(abs(c[ok]-flat)),rank(t[ok]))[0,1]
    breadth=2*u[u>=0].mean()-1
    wing=np.corrcoef(v,r)[0,1]
    tail=(abs(r)>.45)
    return dict(x=x,split=(disagreement(m)+disagreement(l))/2,wing=abs(wing),
        anchor=abs(x-anchor),breadth=abs(breadth),tail=tail[v>.3].mean(),
        signed=breadth,trend=wing,zero=anchor,discrete=1-len(np.unique(c))/len(c),
        concentration=np.mean(abs(r[v>.3])),n=len(r))
def raw():
    f={}
    for split in ('Train','Validation'):
        df=pd.read_parquet(split+'.parquet',columns=KEY)
        for i,g in df.groupby('date_enc'):f[i]=one(g)
    a=pd.DataFrame(f).T.sort_index()
    assert list(a.index)==list(range(275)) and np.isfinite(a).all().all()
    ref=pd.read_csv('Results/V187/daily.csv',index_col=0,float_precision='round_trip')
    np.testing.assert_allclose(a.x,ref.V174,atol=1e-13,rtol=0)
    a['strength']=(a.x-a.x[:49].median()).abs()
    a.to_csv(D/'raw.csv',index_label='day')
    return a
def confidence(a):
    def pct(x):
        h=np.sort(x.iloc[:49])
        return (np.searchsorted(h,x)+.5)/50.
    g=pd.DataFrame({k:pct(a[k]) for k in ['strength','split','wing','anchor','breadth','tail']})
    for k in ['split','wing','anchor']:g[k]=1-g[k]
    g['joint']=(g.strength+g.split)/2
    return g
@njit
def matrix(s,y,b,p):
    # positives in i versus negatives in j, ordered by stock prediction
    k=len(p)
    A=np.zeros((k,k))
    for i in range(k):
        for j in range(k):
            if s[b[i]]>s[b[j+1]-1]:
                A[i,j]=p[i]*(b[j+1]-b[j]-p[j])
                continue
            if s[b[i+1]-1]<s[b[j]]:continue
            lo=b[j];neg=0
            for a in range(b[i],b[i+1]):
                if y[a]==0:continue
                while lo<b[j+1] and s[lo]<s[a]:
                    neg+=1-y[lo];lo+=1
                A[i,j]+=neg
                z=lo
                while z<b[j+1] and s[z]==s[a]:
                    A[i,j]+=.5*(1-y[z]);z+=1
    return A
class Panel:
    def __init__(self,tag,a):
        with np.load('outputs/v21/'+tag+'.npz') as f:d,y,v=[f[k] for k in ['date','label','V19']]
        if tag=='frozen':
            z=d>=175;d,y,v=d[z],y[z],v[z]
        assert np.isfinite(v).all() and np.isin(y,[0,1]).all()
        o=np.lexsort((v,d))
        d=d[o];self.y=y[o].astype('int64');v=v[o]
        self.d,self.j,self.n=np.unique(d,return_inverse=True,return_counts=True)
        self.b=np.r_[0,self.n.cumsum()]
        self.r=np.concatenate([rank(v[l:h]) for l,h in zip(self.b,self.b[1:])])
        self.p=np.add.reduceat(self.y,self.b[:-1]);self.rate=self.p/self.n
        self.den=np.outer(self.p,self.n-self.p)
        self.x=a.x.to_numpy()[self.d]
        assert np.array_equal(a.n.to_numpy()[self.d],self.n)
        self.base=self.eval(0,check=True)
        self.auc=self.base.sum()/self.den.sum()
        if tag!='offset_225':
            assert abs(self.auc-pd.read_csv('Results/V188/summary.csv',index_col=0).at[tag,'V174'])<1e-11
        self.tag=tag
    def eval(self,k,power=1,check=False):
        w=np.broadcast_to(k,len(self.d))
        z=self.x[self.j]+np.maximum(1e-7,w/np.sqrt(self.n-1))[self.j]*self.r*(2*abs(self.r))**(power-1)
        if power!=1:z+=1.e-9*self.r
        win=matrix(z,self.y,self.b,self.p)
        if check:assert abs(win.sum()/self.den.sum()-roc_auc_score(self.y,z))<1e-12
        return win
    def masks(self):
        i=self.d[:,None];j=self.d[None,:];far=abs(i-j)>=12
        a=self.rate[:,None];b=self.rate[None,:]
        ok=(self.x[:,None]-self.x[None,:])*(a-b)>0
        opp=((a>=.8)&(b<=.2))|((a<=.2)&(b>=.8))
        masks={}
        for end in (250,275):
            h=far&(i<end)&(j<end)
            for title,u in dict(far=h,correct=h&ok,wrong=h&~ok,opp_ok=h&opp&ok,opp_bad=h&opp&~ok,
                                close_ok=h&ok&(abs(a-b)>.3),similar=h&(abs(a-b)<.1)).items():
                masks[title+str(end)]=u
        masks['cross']=(i<250)!=(j<250)
        return masks
def candidates(g):
    yield 'V190',2,1
    yield 'fixed1',1.,1
    yield 'fixed3',3.,1
    for col in g:
        c=g[col].to_numpy()
        for name,w in [('protect',3.5-3*c),('reverse',.5+3*c)]:
            yield col+'_'+name,w,1
    for col in ['joint','strength','breadth','fixed']:
        yield col+'_cubic',2 if col=='fixed' else 3.5-3*g[col].to_numpy(),3
def analyze(a,g):
    rows=[]
    h=Panel('early',a)
    q=pd.DataFrame(dict(day=h.d,rate=h.rate,auc=h.base.diagonal()/h.den.diagonal())).set_index('day')
    q['hit']=((a.x.loc[q.index]-a.x.iloc[:49].median())*(q.rate-.5)>0).astype(int)
    q['extreme']=(abs(q.rate-.5)>=.30-1e-10).astype(int)
    for k in g:
        q[k]=g[k]
        for phase,start,end in [('train',50,249),('val',250,274)]:
            for group,t in q.loc[start:end].groupby((3*g[k]).astype(int)):
                rows.append(dict(key=k,phase=phase,level=group,n=len(t),hit=t.hit.mean(),extreme=t.extreme.mean(),
                   ext_n=t.extreme.sum(),ext_hit=t.loc[t.extreme==1,'hit'].mean(),auc=t.auc.mean()))
    q.to_csv(D/'diagnostic_days.csv')
    pd.DataFrame(rows).to_csv(D/'diagnostic.csv',index=False)
def run():
    a=raw();g=confidence(a);analyze(a,g)
    rows=[];pairs=[]
    for tag in ['100','150','200','offset_75','offset_125','offset_175','frozen','validation','early']:
        h=Panel(tag,a)
        if tag=='early':masks=h.masks()
        for name,k,pow0 in candidates(g.loc[h.d]):
            w=h.eval(k,pow0,name in ('joint_protect','fixed_cubic'))
            assert np.all(w.diagonal()==h.base.diagonal())
            delta=w-h.base
            rows.append(dict(tag=tag,name=name,k=np.mean(k),ref=h.auc,gain=delta.sum()/h.den.sum(),auc=w.sum()/h.den.sum()))
            if tag=='early':
                z=dict(name=name)
                for key,m in masks.items():
                    z[key]=delta[m].sum()/h.den[m].sum() if m.any() else np.nan
                pairs.append(z)
    t=pd.DataFrame(rows);v=t.pivot(index='name',columns='tag',values='gain')
    v['main']=v[['100','150','200']].mean(axis=1)
    v['offset']=v.filter(like='offset').mean(axis=1)
    v=v.join(pd.DataFrame(pairs).set_index('name'))
    t.to_csv(D/'windows.csv',index=False);v.to_csv(D/'summary.csv')
    ref=pd.read_csv('Results/V190/windows.csv').query('k==2').set_index('tag')
    np.testing.assert_allclose(v.loc['V190',ref.index],ref.gain,atol=1e-12)
    print(v[['main','offset','frozen','validation','far250','far275','cross','correct250','opp_ok275']].round(5).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()
