"""Rank-edge participation as an event score. Calendar-level evaluation."""
from stress_v183 import inputs,pd,np,Path,threadpool_limits,roc_auc_score
from anchor_v181 import rank
D=Path('Results/V185')
def make():
    rows=[]
    for k in ['Train','Validation']:
        a=pd.read_parquet(k+'.parquet',columns=['date_enc','feature013','feature011'])
        for i,g in a.groupby('date_enc'):
            r=rank(g.feature013)*2;t=rank(g.feature011)+.5
            q=dict(d=i)
            for frac in [20,30,40]:
                for tail in [5,10,15]:
                    z=abs(r)>1-2*tail/100;hot=t>1-frac/100
                    q[f'h{frac}_e{tail}']=z[hot].mean()
            rows.append(q)
    return pd.DataFrame(rows).set_index('d')
def score(u,v):
    if u.sum()==0 or (~u).sum()==0:return np.nan
    return roc_auc_score(u,v)
def run():
    s,l=inputs();f=make();y=(l.p/l.n).to_numpy()
    a=pd.read_csv('Results/V179/daily.csv',index_col=0)
    np.testing.assert_allclose(f.h30_e10,a.edge_high,atol=1e-14)
    z=a[['S','dependence','zero','odd','level','spread','b','edge_high','edge_low','range','high','low','middle','gradient','pastabs','persistent','flipturn','span','retAbs','sd','limit','turnspread']].assign(d=abs(s.V174-s.anchor),mag=abs(a.odd),breadth=abs(a.b-.5),turnDiff=abs(a.up_high-a.up_low),middleDev=abs(a.up_mid-.5))
    z=z.assign(strength=-a.S,gap=a.edge_high-a.edge_low,anchored=-s.high).join(f)
    z.to_csv(D/'scores.csv')
    rows=[];alerts=[];blocks=[]
    for lo,hi in [(50,150),(150,250),(50,250),(250,275)]:
        for tail in [.15,.2,.25,.3]:
            q=y[lo:hi];up=q>=1-tail;dn=q<=tail;ev=up|dn
            for k,series in z.items():
                v=series.to_numpy()[lo:hi]
                rows.append(dict(start=lo,last=hi-1,tail=tail,key=k,n=ev.sum(),event=score(ev,v),
                    rise_vs_normal=score(up[~dn],v[~dn]),fall_vs_normal=score(dn[~up],v[~up]),direction=score(up[ev],v[ev])))
            if tail!=.2:continue
            for k in ['edge_high','gradient','strength','flipturn']:
                ref=49 if lo<250 else 249
                t=np.quantile(z[k].iloc[:ref],.8)
                x=z[k].to_numpy()[lo:hi]
                hit=x>=t
                alerts.append(dict(start=lo,last=hi-1,key=k,ref=ref,threshold=t,total=len(ev),events=ev.sum(),alerts=hit.sum(),extreme=sum(hit&ev),up=sum(hit&up),down=sum(hit&dn)))
                if (lo,hi) not in [(50,250),(250,275)]:continue
                rng=np.random.default_rng(185)
                for block in ([5,25] if hi==250 else [5]):
                    n=len(q)//block
                    w=rng.multinomial(n,np.ones(n)/n,4096).repeat(block,axis=1)
                    a1=x[ev];a2=x[~ev]
                    order=.5+.5*np.sign(a1[:,None]-a2[None,:])
                    denom=w[:,ev].sum(1)*w[:,~ev].sum(1)
                    valid=denom>0
                    vals=((w[:,ev]@order)*w[:,~ev]).sum(1)[valid]/denom[valid]
                    blocks.append(dict(start=lo,key=k,block=block,n=valid.sum(),p05=np.quantile(vals,.05),p95=np.quantile(vals,.95),above=(vals>.5).mean()))
    r=pd.DataFrame(rows);r.to_csv(D/'auc.csv',index=False)
    j=pd.DataFrame(alerts);j.to_csv(D/'alerts.csv',index=False)
    m=pd.DataFrame(blocks);m.to_csv(D/'blocks.csv',index=False)
    print(r[(r['key'].str.startswith('h')|r.key.isin(['gradient','strength','flipturn']))&(r['tail']==.2)].pivot(index='key',columns=['start','last'],values='event').round(4))
    print(r[r.key=='edge_high'].round(4).to_string(index=False))
    print(j[j.key=='edge_high'].round(4).to_string(index=False))
    print(m[m.key=='edge_high'].round(4).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
