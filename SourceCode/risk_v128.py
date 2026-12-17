"""Evaluate uncertainty on existing Train OOF scores. No Test inputs."""
import argparse
from hashlib import sha256
from datetime import datetime,timezone
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from pair_scores_v36 import Table
from market_evaluation import compare_matrix
from estimate_v127 import sample,MODES
from replay_v126 import table,public,NAMES,RECENT,REF
OUT=Path('Results/V128')
def estimate(delta):
    x=np.asarray(delta,float)
    assert x.ndim==1 and np.isfinite(x).all()
    m=np.median(x)
    var=x.var()
    center=m*m*m/(m*m+var) if var+m*m>0 else 0.
    r=np.quantile(abs(x-center),.8)
    lo,hi=np.quantile(x,[.1,.9])
    return dict(median=m,sd=np.sqrt(var),damped=center,lo=lo,hi=hi,left=center-r,right=center+r,
                win=(x>0).mean(),loss_005=(x<-.005).mean(),beat_005=(x>.005).mean())
def scheme(mode,validation):
    return {'random18':(18,1),'random5':(5,1),'gap12':(2 if validation else 4,12)}[mode]
def simulate(tables,k,spacing):
    return np.vstack([sample(t,k,spacing,128710+i*10+k) for i,t in enumerate(tables)])
def step_scores(panels):
    rows=[]
    for gap in range(8,17):
        per=np.mean([t.subset((t.days-t.days[0])%gap==j).complete() for t in panels for j in range(gap)],axis=0)
        for n in (14,6):
            x=per[-n:]
            y=public().to_numpy()[-n:]
            rows.append(dict(gap=gap,n=n,rho=spearmanr(x,y).statistic,
                correct=sum((x[i]-x[j])*(y[i]-y[j])>0 for i,j in combinations(range(n),2)),
                V122_vs_V121=x[-1]-x[-2],V122_vs_V73=x[-1]-x[-3]))
    return pd.DataFrame(rows)
def evaluate():
    panels=[table(k) for k in ('100','150','200','validation')]
    out=[]
    for h in (1,2,3,4):
        if h==4:
            past=panels[:3]
            target='public'
        else:
            target=str(panels[h].days.min())
            past=[t.subset(t.days<=int(target)-2) for t in panels[:h]]
        for mode in MODES:
            k,spacing=scheme(mode,h==3)
            train=simulate(past,k,spacing)
            truth=public().to_numpy()[None,:] if h==4 else sample(panels[h],k,spacing,128800+h*10+k)
            for key,ref in zip(RECENT,REF):
                i,j=NAMES.index(key),NAMES.index(ref)
                y=truth[:,i]-truth[:,j]
                z=estimate(train[:,i]-train[:,j])
                family='stock' if key in ('V12','V21','V73') else 'market'
                row=dict(target=target,key=key,ref=ref,mode=mode,family=family,actual=y.mean(),**z)
                for method,v in dict(tie=0,median=z['median'],damped=z['damped'],split=z['median'] if family=='stock' else 0).items():
                    row[method+'_mae']=np.mean(abs(y-v))
                    row[method+'_sign']=np.mean(y*v>0)
                for method,a,b in [('plain',z['lo'],z['hi']),('adjusted',z['left'],z['right'])]:
                    row[method+'_cover']=np.mean((y>=a)&(y<=b))
                    row[method+'_score']=b-a+10*np.mean(np.maximum(a-y,0)+np.maximum(y-b,0))
                out.append(row)
    f=pd.DataFrame(out)
    f.to_csv(OUT/'detail.csv',index=False)
    cols=[c for c in f if c.endswith(('_mae','_cover','_score','_sign'))]
    w=f[f.target!='public']
    a=pd.concat([w.groupby('mode')[cols].mean(),w.groupby('family')[cols].mean(),
                 w[cols].mean().to_frame('simulation').T,f[f.target=='public'][cols].mean().to_frame('public').T])
    a.to_csv(OUT/'summary.csv')
    s=step_scores(panels[:3])
    s.to_csv(OUT/'spacing.csv',index=False)
    print(a.T.round(6).to_string())
    print(s[s.n==14].round(6).to_string(index=False))

def candidate_tables(path,reference):
    # Three fresh historical folds with keys and scores. No labels in the candidate.
    df=pd.read_csv(path)
    assert set(df)=={'origin','date_enc','sample_id','score'}
    assert set(df.origin)=={100,150,200} and df.sample_id.is_unique
    assert np.isfinite(df.score).all()
    tabs=[]
    for a in (100,150,200):
        t=table(str(a))
        f=pd.read_parquet(f'outputs/v10/baseline_{a}.parquet',columns=['sample_id','date_enc','label'],
            filters=[('date_enc','>=',a),('date_enc','<=',a+49)])
        part=df[df.origin==a]
        assert len(part)==len(f)
        r=f.merge(part,on=['sample_id','date_enc'],how='left',validate='1:1',sort=False)
        assert r.score.notna().all() and r.date_enc.is_monotonic_increasing
        dates,n=np.unique(r.date_enc,return_counts=True)
        np.testing.assert_array_equal(t.days,dates)
        y=r.label.to_numpy()
        bounds=np.r_[0,n.cumsum()]
        pos=np.add.reduceat(y,bounds[:-1]).astype(float)
        np.testing.assert_array_equal(np.outer(pos,n-pos),t.den)
        win=compare_matrix(y,r.score.to_numpy(),bounds)
        tabs.append(Table(t.days,np.stack([t.wins[NAMES.index(reference)],win]),t.den))
    return tabs
def report(tabs,baseline):
    rows=[]
    for mode in MODES:
        sim=simulate(tabs,*scheme(mode,False))
        z=estimate(sim[:,1]-sim[:,0])
        rows.append(dict(mode=mode,anchor=baseline,shadow=baseline+z['damped'],
                         range_low=baseline+z['left'],range_high=baseline+z['right'],**z))
    return pd.DataFrame(rows)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--oof',type=Path)
    parser.add_argument('--reference',default='V122',choices=NAMES)
    parser.add_argument('--save',type=Path)
    args=parser.parse_args()
    with threadpool_limits(1):
        if args.oof:
            data=report(candidate_tables(args.oof,args.reference),public()[args.reference])
            data['reference']=args.reference
            data['oof_sha256']=sha256(args.oof.read_bytes()).hexdigest()
            data['scorer_sha256']=sha256(Path(__file__).read_bytes()).hexdigest()
            data['created_utc']=datetime.now(timezone.utc).isoformat()
            print(data.round(6).to_string(index=False))
            if args.save:data.to_csv(args.save,mode='x',index=False)
        else:
            assert not args.save
            evaluate()


