"""V84: joint-universe dynamic adjacency audit from training inputs only."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

OUT=Path('Results/V84')
N=4096
LAYERS=['shareholder','industry','analyst']


def edge_snapshot(u,k,weight):
    i=k//N
    j=k%N
    deg=np.bincount(i,minlength=N)+np.bincount(j,minlength=N)
    total=np.bincount(i,weight,minlength=N)+np.bincount(j,weight,minlength=N)
    q=deg[u]
    z=total[u]
    return dict(active=(q>0).mean(),total=z.sum()/2,deg_sd=q.std(),
                strength_sd=z.std(),weight_avg=weight.mean(),
                weight_sd=weight.std(),one=(weight==1).mean(),
                multi=(weight>=3).mean(),max_weight=weight.max(),
                strong_sum=(weight-1).sum(),heavy_ratio=np.square(weight.astype(float)).sum()/weight.sum())


def run():
    rel=pq.ParquetFile('Relation.parquet',read_dictionary=['relation'])
    panel=pq.ParquetFile('Train.parquet')
    prev=np.zeros(N,bool)
    old={k:np.zeros(N*N,np.uint8) for k in LAYERS}
    past={k:np.array([],dtype=int) for k in LAYERS}
    rows=[]
    for t in range(250):
        x=panel.read_row_group(t,columns=['date_enc','Stk_enc'],use_threads=False)
        nodes=x['Stk_enc'].to_numpy()
        assert np.all(x['date_enc'].to_numpy()==t) and len(nodes)==len(np.unique(nodes))
        assert nodes.max()<N and nodes.min()>=0
        present=np.zeros(N,bool)
        present[nodes]=True
        r=rel.read_row_group(t,use_threads=False)
        assert np.all(r['date_enc'].to_numpy()==t)
        cat=r['relation'].combine_chunks()
        u,v,w=(r[k].to_numpy() for k in ['Stk_enc1','Stk_enc2','weight'])
        assert np.all(u<v) and present[u].all() and present[v].all()
        assert w.max()<256 and w.min()>=1 and (w==np.floor(w)).all()
        ids=u*N+v
        assert set(cat.dictionary.to_pylist())==set(LAYERS)
        for i,name in enumerate(cat.dictionary.to_pylist()):
            mask=cat.indices.to_numpy()==i
            k=ids[mask]
            weight=w[mask].astype(np.uint8)
            feat=edge_snapshot(nodes,k,weight)
            a=old[name]
            pk=past[name]
            keep=present[pk//N]&present[pk%N]
            common=prev[k//N]&prev[k%N]
            oldw=a[k]
            d=weight.astype(np.int16)-oldw
            added=(oldw==0)&common
            rise=(oldw>0)&(d>0)
            fall=d<0
            surviving=(oldw>0)
            if t:
                assert (common|~surviving).all()
                inc=added.sum()
                n_common=keep.sum()
                lost=n_common-surviving.sum()
                events=rise.sum()+fall.sum()+inc+lost
                row=dict(n_common=n_common,added=inc,lost=lost,rise=rise.sum(),fall=fall.sum(),
                         events=events,enter=(~common).sum(),exit=(~keep).sum(),
                         entered_nodes=(present&~prev).sum(),exited_nodes=(~present&prev).sum(),
                         net_weight=weight[common].sum(dtype=float)-a[pk[keep]].sum(dtype=float),
                         change_rate=events/(inc+n_common))
                assert len(k)-len(pk)==inc-lost+row['enter']-row['exit']
            else:
                row={}
            a[pk]=0
            a[k]=weight
            assert a.sum(dtype=np.int64)==weight.sum(dtype=np.int64)
            past[name]=k
            rows.append(dict(date_enc=t,layer=name,n=len(nodes),edges=len(k),**feat,**row))
        prev=present
        if t%50==49:
            print(t+1,flush=True)
    out=pd.DataFrame(rows)
    out.to_csv(OUT/'dynamics.csv',index=False)
    for layer,g in out.groupby('layer'):
        print(layer,g.events.describe())
        print(g.nlargest(15,'events')[['date_enc','events','added','lost','rise','fall','net_weight']].to_string(index=False))


if __name__=='__main__':
    run()
