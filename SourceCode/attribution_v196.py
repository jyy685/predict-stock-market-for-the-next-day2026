"""V196. Exact decomposition of historic gains; no online data used."""
from asymmetric_v194 import D,E,Panel,aux,np,pd,Path,threadpool_limits
from confidence_v191 import njit
F=Path('Results/V196')
@njit
def crossed(s,x,b,y):
    k=len(x)
    count=np.zeros((k,k));value=np.zeros_like(count)
    for i in range(k):
        for j in range(k):
            if x[i]<=x[j] or s[b[i]]>s[b[j+1]-1]:continue
            # i starts higher. Count j outranking i; collect truth[j]-truth[i].
            c=b[i];pos=0
            for t in range(b[j],b[j+1]):
                while c<b[i+1] and s[c]<s[t]:
                    pos+=y[c];c+=1
                count[i,j]+=c-b[i]
                value[i,j]+=(c-b[i])*y[t]-pos
                z=c
                while z<b[i+1] and s[z]==s[t]:
                    count[i,j]+=.5;value[i,j]+=.5*(y[t]-y[z]);z+=1
    return count,value
def run():
    a=pd.read_csv(D/'raw.csv',index_col=0,float_precision='round_trip')
    px=pd.read_csv('Results/V193/prices.csv',index_col=0)
    audit=pd.read_csv(E/'audit.csv',index_col='tag')
    out=[]
    for tag in audit.index:
        h=Panel(tag,a)
        z=aux(h,a,px)['mean122']
        hi=h.x[:,None]>h.x[None,:];u=h.d[:,None];v=h.d[None,:]
        assert len(np.unique(h.x))==len(h.x)
        far=abs(u-v)>=12
        diff=h.rate[:,None]-h.rate[None,:]
        agree=z[:,None]>z[None,:]
        near=abs(h.x[:,None]-h.x[None,:])<2/np.sqrt(np.mean(h.n)-1)
        extreme=(np.maximum(h.rate[:,None],h.rate[None,:])>=.8)&(np.minimum(h.rate[:,None],h.rate[None,:])<=.2)
        subsets={'all':hi}
        for name,mask in [('window',hi),('train',hi&far&(u<250)&(v<250)),('far',hi&far),('cross',hi&((u<250)!=(v<250)))]:
            if name!='window' and tag!='early':continue
            for k,q in dict(all=mask,agree=mask&agree,opposed=mask&~agree,close_agree=mask&near&agree,
                            close_opposed=mask&near&~agree,extreme=mask&extreme,correct=mask&(diff>0),incorrect=mask&(diff<0)).items():
                if q.any():subsets[name+'_'+k]=q
        for method,zz in [('V190',np.zeros(len(z))),('V194',z)]:
            s=h.x[h.j]+2*(h.r+abs(h.r)*zz[h.j])/np.sqrt(h.n[h.j]-1)
            c,w=crossed(s,h.x,h.b,h.y)
            null=-diff*c
            if method=='V194':
                assert abs(w.sum()/h.den.sum()-audit.at[tag,'gain'])<1.e-12
            if tag=='early':
                v0=np.load(E/'paired.npz')['mean122' if method=='V194' else 'V190']
                np.testing.assert_array_equal(w+w.T,v0+v0.T)
            for group,q in subsets.items():
                den=h.den.sum() if group=='all' else (h.den+h.den.T)[q].sum()
                out.append(dict(tag=tag,model=method,subset=group,pairs=q.sum(),hit=(diff[q]>0).mean(),
                    changed_pairs=(c[q]>0).sum(),fraction=c[q].sum()/np.outer(h.n,h.n)[q].sum(),
                    market=null[q].sum()/den,stock=(w-null)[q].sum()/den,total=w[q].sum()/den))
    df=pd.DataFrame(out);df.to_csv(F/'attribution.csv',index=False)
    print(df[((df.tag=='early')&df.subset.isin(['train_all','train_close_agree','train_close_opposed','train_extreme','far_all','cross_all']))|((df.subset=='all')&df.tag.isin(['100','150','200','validation']))].round(6).to_string(index=False))
    print(df[(df.tag=='validation')&df.subset.str.contains('close')].round(5).to_string(index=False))
def check_gaps():
    a=pd.read_csv(D/'raw.csv',index_col=0,float_precision='round_trip')
    px=pd.read_csv('Results/V193/prices.csv',index_col=0)
    out=[];robust=[]
    for tag in ['early','validation']:
        h=Panel(tag,a);z=aux(h,a,px)['mean122']
        gap=(h.x[:,None]-h.x[None,:])*np.sqrt(h.n.mean()-1)/2
        ii,jj=np.where((gap>0)&(gap<1))
        q=pd.DataFrame(dict(i=h.d[ii],j=h.d[jj],bucket=(gap[ii,jj]*4).astype(int),agree=z[ii]>z[jj],hit=h.rate[ii]>h.rate[jj]))
        if tag=='early':q=q[(q.i<250)&(q.j<250)&(abs(q.i-q.j)>=12)]
        for k in [-1]+(list(range(50,250,25)) if tag=='early' else []):
            t=q if k==-1 else q[~q.i.between(k,k+24)&~q.j.between(k,k+24)]
            u=t.groupby(['bucket','agree']).hit.agg(['size','mean']).reset_index()
            if k==-1:out.append(u.assign(tag=tag))
            pivot=u.pivot(index='bucket',columns='agree',values='mean').dropna()
            diff=pivot[True]-pivot[False]
            robust.append(dict(tag=tag,omit=k,n=len(t),bins=len(diff),min_gap=diff.min(),avg_gap=diff.mean()))
    pd.concat(out).to_csv(F/'distance.csv',index=False)
    pd.DataFrame(robust).to_csv(F/'omit.csv',index=False)
    print(pd.concat(out).round(4).to_string(index=False));print(pd.DataFrame(robust).round(4).to_string(index=False))

if __name__=='__main__':
    with threadpool_limits(1):
        run()
        check_gaps()
