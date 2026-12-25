from asymmetric_v194 import D,E,Panel,aux,score,np,pd,Path,threadpool_limits
from confidence_v191 import draw
F=Path('Results/V195')
def methods(h,a,px):
    x=aux(h,a,px)
    m,q=x['mean122'],x['distinct']
    z=(m+q)/2
    yield 'reliable',2-abs(z),z
    yield 'average',2.,z
    yield 'disagree',2-abs(m-q)/2,m
def run():
    a=pd.read_csv(D/'raw.csv',index_col=0,float_precision='round_trip')
    px=pd.read_csv('Results/V193/prices.csv',index_col=0)
    v=dict(np.load(E/'paired.npz'));rows=[]
    for tag in ['100','150','200','offset_75','offset_125','offset_175','frozen','validation','early']:
        h=Panel(tag,a)
        for name,k,z in methods(h,a,px):
            delta=score(h,'skew',np.broadcast_to(k,len(h.d))[h.j],z,tag in ['100','validation'])-h.base
            assert np.all(delta.diagonal()==0)
            rows.append(dict(tag=tag,name=name,gain=delta.sum()/h.den.sum()))
            if tag=='early':v[name]=delta
    t=pd.DataFrame(rows).pivot(index='name',columns='tag',values='gain')
    print(t.round(5).to_string());t.to_csv(F/'windows.csv')
    out=[];boot=[];parts=[];masks=h.masks()
    for key,delta in v.items():
        for name,u in masks.items():
            parts.append(dict(key=key,subset=name,days=np.any(u,axis=0).sum(),pairs=u.sum()//2,
               gain=delta[u].sum()/h.den[u].sum(),vs190=(delta-v['V190'])[u].sum()/h.den[u].sum()))
    for end in [250,275]:
        n=end-50
        mask=masks['far'+str(end)]
        # Resample non-overlapping date blocks, not individual stocks.
        ct=n//25
        w=np.random.default_rng(195).multinomial(ct,np.ones(ct)/ct,4096).repeat(25,axis=1)
        w=np.vstack([w,(1-np.eye(ct)).repeat(25,axis=1)])
        w=np.pad(w,((0,0),(0,275-end)))
        def totals(x):return ((w@(mask*x))*w).sum(axis=1)
        den=totals(h.den);assert (den>0).all()
        for key,delta in v.items():
            for ref,mat in [('V188',delta),('V190',delta-v['V190'])]:
                s=totals(mat)/den
                boot.append(dict(end=end-1,key=key,ref=ref,omit_min=s[4096:].min(),omit_max=s[4096:].max(),
                   positive=np.mean(s[:4096]>0),p05=np.quantile(s[:4096],.05),p95=np.quantile(s[:4096],.95)))
        for length in [5,13,18]:
            if (length-1)*12>=n:continue
            ix=draw(np.ones(n),length,16384,1190+length*7+12+end,g=12)
            def pick(u):return u[ix[:,:,None],ix[:,None,:]].sum((1,2))
            total=pick(h.den);auc=pick(h.base)/total
            diff=pick(v['V190'])/total
            span=np.ptp(h.x[ix],axis=1)
            top=span>=np.quantile(span,.75)
            for key,delta in v.items():
                gain=pick(delta)/total
                for name,u in dict(all=auc>0,strong=auc>=.65,wide=top,wide_strong=top&(auc>=.65)).items():
                    t=gain[u];rel=t-diff[u]
                    out.append(dict(end=end-1,length=length,key=key,group=name,n=len(t),ref=auc[u].mean(),gain=t.mean(),
                         p05=np.quantile(t,.05),med=np.median(t),p95=np.quantile(t,.95),win=(t>0).mean(),tie=(t==0).mean(),
                         gap=(t>=.0045).mean(),loss=(t<=-.01).mean(),vs190=rel.mean(),win190=(rel>0).mean()))
    for name,data in [('stress',out),('blocks',boot),('pairs',parts)]:pd.DataFrame(data).to_csv(F/(name+'.csv'),index=False)
    models=['V190','cubic','joint','wing','distinct','mean122','mean122_shift','mean122_alone','average','reliable','disagree']
    t=pd.DataFrame(out)
    print(t[(t.end==274)&(t.length==5)&t.key.isin(models)&(t.group!='wide_strong')][['key','group','n','gain','win','gap','loss','vs190']].round(5).to_string(index=False))
    b=pd.DataFrame(boot)
    print(b[(b.end==249)&b.key.isin(models)&(b.ref=='V190')].round(5).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
