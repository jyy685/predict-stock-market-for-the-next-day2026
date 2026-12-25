from extremes_v197 import Study,setup,tags,Path,np,pd,threadpool_limits
F=Path('Results/V207')
def rank_ref(s,l,r):
    x=np.sort(s.iloc[l:r])
    return (np.searchsorted(x,s,'left')+np.searchsorted(x,s,'right')+1)/(len(x)+1)-1
def run():
    data=setup()
    H=pd.read_csv('Results/V201/credit.csv',index_col=0,float_precision='round_trip').high
    A=pd.read_csv('Results/V203/raw.csv',index_col=0,float_precision='round_trip').bin20
    rows=[];blocks=[];details=[]
    audit=pd.read_csv('Results/V206/audit.csv').query("name=='double_blend'").set_index('tag')
    for tag in tags+['offset_225']:
        h=Study(tag,data)
        assert abs(h.check_value-audit.at[tag,'ref'])<1e-12
        stop=99 if tag=='frozen' else int(h.d.min())-1
        for k,l,r in [('fixed',0,49),('first',0,24),('last',24,49),('expand',0,stop)]:
            assert r<=250
            q=(rank_ref(H,l,r)+rank_ref(A,l,r))[h.d]/2
            center=h.M/(1+h.M**2)+q/4
            z=h.compute(center,h.r,tag=='offset_225')
            if k=='fixed':assert abs(z.sum()/h.den.sum()-audit.at[tag,'gain'])<1e-12
            rows.append(dict(tag=tag,scale=k,gain=z.sum()/h.den.sum()))
        if tag!='early':continue
        with np.load('Results/V205/early.npz') as f:buf={x:f[x] for x in ['add_blend','double_blend','sign_blend','double']}
        def auc(mat,j):
            g=np.ix_(j,j)
            return mat[g].sum()/h.den[g].sum()
        for size in [25,50]:
            for start in range(50,276-size):
                j=(h.d>=start)&(h.d<start+size)
                vals={k:auc(v,j) for k,v in buf.items()}
                blocks.append(dict(size=size,start=start,end=start+size-1,ref=auc(h.ref,j),**vals,extra_Q=vals['double_blend']-vals['double']))
        for i in range(50,275,25):
            for j in range(i+25,275,25):
                b=((h.d>=i)&(h.d<i+25))[:,None]&((h.d>=j)&(h.d<j+25))[None,:]
                b=(b|b.T)&(abs(h.d[:,None]-h.d[None,:])>=12)
                vals={k:v[b].sum()/h.den[b].sum() for k,v in buf.items()}
                details.append(dict(i=i,j=j,**vals,extra_Q=vals['double_blend']-vals['double']))
    s=pd.DataFrame(rows).pivot(index='tag',columns='scale',values='gain')
    s.to_csv(F/'reference.csv');print(s.round(5))
    b=pd.DataFrame(blocks);b.to_csv(F/'rolling.csv',index=False)
    print(b[(b['size']==25)&(b.start%25==0)].round(5).to_string(index=False))
    d=pd.DataFrame(details);d.to_csv(F/'stages.csv',index=False)
    print((d.iloc[:,2:]>0).sum(),len(d))
    for k,q in b.groupby('size'):print(k,len(q),(q.iloc[:,4:]>0).sum(),q.double_blend.min(),q.double_blend.max())
if __name__=='__main__':
    with threadpool_limits(1):run()
