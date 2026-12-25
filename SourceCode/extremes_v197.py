"""Historical comparisons with the fixed V194, never loads inference data."""
from asymmetric_v194 import D,E,Panel,aux,score,np,pd,Path,threadpool_limits,matrix,roc_auc_score
from confidence_v191 import draw
base=Path('Results/V197')
tags=['100','150','200','offset_75','offset_125','offset_175','frozen','validation','early']
def setup():
    a=pd.read_csv(D/'raw.csv',index_col=0,float_precision='round_trip')
    px=pd.read_csv('Results/V193/prices.csv',index_col=0,float_precision='round_trip')
    f=pd.concat([pd.read_csv(f'Results/V{k}/features.csv',index_col=0) for k in [109,115]])
    assert f.index.tolist()==a.index.tolist()==list(range(275))
    return a,px,f
class Study(Panel):
    def __init__(self,tag,data):
        a,px,f=data
        super().__init__(tag,a)
        self.M=aux(self,a,px)['mean122']
        self.q=aux(self,a,px)['distinct']
        self.unit=2/np.sqrt(self.n-1)
        self.ab=np.add.reduceat(abs(self.r),self.b[:-1])/self.n
        self.mean=self.ab*self.M
        self.dev=self.r+(abs(self.r)-self.ab[self.j])*self.M[self.j]
        self.ref=score(self,'skew',2,self.M)
        if tag=='offset_225':
            t=pd.read_csv('Results/V206/audit.csv')
            self.check_value=t.loc[t.tag==tag,'ref'].iloc[0]
        else:
            self.check_value=pd.read_csv(E/'audit.csv',index_col=0).at[tag,'auc']
        assert abs(self.ref.sum()/self.den.sum()-self.check_value)<1.e-12
        self.f=f.loc[self.d]
        self.m=self.make_masks()
    def make_masks(self):
        u=self.d[:,None];v=self.d[None,:]
        r=self.rate[:,None];s=self.rate[None,:]
        hi,lo=np.maximum(r,s),np.minimum(r,s)
        dx=self.x[:,None]-self.x[None,:];dm=self.M[:,None]-self.M[None,:]
        near=abs(dx)<2/np.sqrt(self.n.mean()-1)
        far=abs(u-v)>=12
        active=far&(u<250)&(v<250) if self.tag=='early' else (u!=v)
        event=((r<=.2)|(r>=.8)).astype(int)+((s<=.2)|(s>=.8)).astype(int)
        def opp(t):return (hi>=1-t)&(lo<=t)
        o=opp(.20)
        m=dict(eval=active,opp=active&o,opp15=active&opp(.15),opp25=active&opp(.25),side=active&(event==2)&~o,
            single=active&(event==1),ordinary=active&(event==0),agree=active&near&(dx*dm>0),disagree=active&near&(dx*dm<0),
            opp_ok=active&o&(dx*(r-s)>0),opp_bad=active&o&(dx*(r-s)<0))
        if self.tag=='early':m.update(far=far,cross=(u<250)!=(v<250),all_opp=far&o,tr=(u<250)&(v<250))
        return m
    def compute(self,center,dev,verify=False):
        z=self.x[self.j]+self.unit[self.j]*(center[self.j]+dev)
        assert np.isfinite(z).all()
        mat=matrix(z,self.y,self.b,self.p)
        assert np.all(mat.diagonal()==self.ref.diagonal())
        if verify:
            assert abs(roc_auc_score(self.y,z)-mat.sum()/self.den.sum())<1e-12
            for i,(a,b) in enumerate(zip(self.b,self.b[1:])):
                assert np.all(np.diff(z[a:b])>=0)
                assert abs(z[a:b].mean()-self.x[i]-self.unit[i]*center[i])<1e-12
        return mat-self.ref
    def report(self,delta):
        out=dict(gain=delta.sum()/self.den.sum(),baseline=self.check_value)
        for k,m in self.m.items():
            out[k]=delta[m].sum()/self.den[m].sum() if m.any() else np.nan
        return out
def summarize(rows,dest):
    s=pd.DataFrame(rows)
    s.to_csv(dest/'windows.csv',index=False)
    v=s.pivot(index='name',columns='tag',values='gain')
    v['main']=v[['100','150','200']].mean(axis=1)
    v['offset']=v.filter(like='offset').mean(axis=1)
    v=v.join(s[s.tag=='early'].set_index('name').drop(columns=['tag','gain','baseline']))
    v['val_opp']=s[s.tag=='validation'].set_index('name').opp
    v.to_csv(dest/'summary.csv')
    print(v[['main','offset','frozen','validation','eval','opp','single','ordinary','disagree','cross','val_opp']].round(6).to_string())
def run():
    a=setup();rows=[];leave=[]
    for tag in ['early','validation']:
        h=Study(tag,a)
        delta=h.ref-h.base
        for key in ['ordinary','single','side','opp','opp_ok','opp_bad','opp15','opp25','eval']:
            m=h.m[key];dv=delta*m;dn=h.den*m
            if not m.any():continue
            total=h.den[h.m['eval']].sum()
            val=dv.sum()/dn.sum()
            rows.append(dict(tag=tag,group=key,days=m.any(1).sum(),pairs=m.sum()//2,weight=dn.sum()/total,
                gain=val,contribution=dv.sum()/total))
            if key.startswith('opp') and key not in ['opp_ok','opp_bad']:
                for i in np.where(m.any(1))[0]:
                    z=(dv.sum()-dv[i].sum()-dv[:,i].sum())/(dn.sum()-dn[i].sum()-dn[:,i].sum())
                    leave.append(dict(tag=tag,group=key,day=h.d[i],rate=h.rate[i],gain=z,change=z-val))
        assert np.isclose(sum(q['contribution'] for q in rows if q['tag']==tag and q['group'] in ['ordinary','single','side','opp']),rows[-1]['gain'])
        np.testing.assert_array_equal(h.compute(h.mean,h.dev,True),np.zeros_like(h.ref))
    t=pd.DataFrame(rows);r=pd.DataFrame(leave)
    t.to_csv(base/'contribution.csv',index=False);r.to_csv(base/'leave.csv',index=False)
    print(t.round(6).to_string(index=False))
    print(r.groupby(['tag','group']).gain.agg(['min','max']))
if __name__=='__main__':
    with threadpool_limits(1):run()
