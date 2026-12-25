"""Paired proxies, no inference pool. Same scenarios for all rules."""
from extremes_v197 import np,pd,Study,setup,draw,Path,threadpool_limits
F=Path('Results/V202')
def stress(h,buf,dest,comparison):
    scenarios=[];res=[];jack=[];pairwise=[]
    def evaluate(y,x,group,subset):
        a=x[subset];d=y[subset]
        return dict(group=group,n=len(a),base=a.mean(),gain=d.mean(),median=np.median(d),win=(d>0).mean(),
           tie=(d==0).mean(),p05=np.quantile(d,.05),p95=np.quantile(d,.95),loss=(d<=-.01).mean(),
           gap5=(d>=.00244).mean(),gap71=(d>=.00708).mean())
    for end in [250,275]:
        n=end-50;far=h.m['eval' if end==250 else 'far']
        rng=np.random.default_rng(202)
        count=n//25
        weights=np.vstack([rng.multinomial(count,np.ones(count)/count,8192),1-np.eye(count)])
        w=np.pad(weights.repeat(25,axis=1),((0,0),(0,len(h.d)-n)))
        def total(x):return ((w@(far*x))*w).sum(axis=1)
        den=total(h.den);assert den.min()>0
        for name,m in buf.items():
            r=total(m)/den
            for ref,s in [('V194',r),(comparison,r-total(buf[comparison])/den)]:
                jack.append(dict(end=end-1,name=name,ref=ref,min_omit=s[8192:].min(),max_omit=s[8192:].max(),
                    win=(s[:8192]>0).mean(),p05=np.quantile(s[:8192],.05),p95=np.quantile(s[:8192],.95)))
        for length in [5,13,18]:
            if 1+(length-1)*12>n:continue
            ix=draw(np.ones(n),length,16384,202*length+end,g=12)
            cases=[(str(length),ix)]
            if length==18:
                z=rng.permuted(ix,axis=1)
                assert np.all(np.sort(z,axis=1)==ix)
                cases.extend([('A',z[:,:5]),('B',z[:,5:])])
            for tag,j in cases:
                def pairs(mat):return mat[j[:,:,None],j[:,None,:]].sum((1,2))
                y=pairs(h.den);v=pairs(h.ref)/y
                if tag=='A':strong=v>=.65
                groups=dict(all=v>0,strong=v>=.65)
                if tag=='B':groups.update(Astrong=strong)
                comp=pairs(buf[comparison])/y
                for name,m in buf.items():
                    g=pairs(m)/y
                    for group,subset in groups.items():
                        scenarios.append(dict(end=end-1,case=tag,name=name,**evaluate(g,v,group,subset)))
                    pairwise.append(dict(end=end-1,case=tag,name=name,ref=comparison,mean=(g-comp).mean(),win=(g>comp).mean()))
    for name,y in [('stress',scenarios),('blocks',jack),('pairwise',pairwise)]:
        pd.DataFrame(y).to_csv(dest/(name+'.csv'),index=False)
    t=pd.DataFrame(scenarios)
    print(t[(t.end==274)&(((t.case=='5')&(t.group=='strong'))|((t.case=='18')&(t.group=='all'))|((t.case=='B')&(t.group=='Astrong')))][['case','name','group','n','gain','win','p05','gap71']].round(5).to_string(index=False))
    s=pd.DataFrame(jack);print(s[(s.end==249)&(s.ref=='V194')].round(5).to_string(index=False))
def run():
    h=Study('early',setup())
    with np.load('Results/V201/early.npz') as f:
        buf={k:f[k] for k in ('level2','simple','sign','unbounded','total','adjusted','high')}
    stress(h,buf,F,'level2')
if __name__=='__main__':
    with threadpool_limits(1):run()
