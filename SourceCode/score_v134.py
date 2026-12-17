"""Non-destructive companion to V128 on 3 Train OOF folds. No uploads."""
import argparse
from pathlib import Path
from datetime import datetime,timezone
from hashlib import sha256
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from geometry_v130 import forecast,SCENES,context
from risk_v128 import candidate_tables,report
from replay_v126 import table,NAMES,public
from pair_scores_v36 import Table

def score(tabs,ref):
    assert len(tabs)==3
    for t,a in zip(tabs,(100,150,200)):
        np.testing.assert_array_equal(t.days,np.arange(a,a+50))
        assert t.wins.shape==(2,50,50)
    h=context().loc[:249].drop(columns='y')
    anchor=public()[ref]
    legacy=report(tabs,anchor)
    rows=[]
    for k in (5,13,18):
        preds=[forecast([t],h,[1],[0],k) for t in tabs]
        combined=forecast(tabs,h,[1],[0],k)
        for name in SCENES+['blend']:
            d=np.array([p[name][0] for p in preds])
            damp=np.array([p[name+'_damped'][0] for p in preds])
            rows.append(dict(reference=ref,anchor=anchor,target_days=k,scenario=name,delta=d.mean(),
                damped_delta=combined[name+'_damped'][0],shadow=anchor+combined[name+'_damped'][0],foldwise_damped=damp.mean(),fold100=d[0],fold150=d[1],fold200=d[2],
                positive_folds=int(sum(d>0)),old_gap12=legacy.loc[legacy['mode']=='gap12','shadow'].iloc[0],
                old_random18=legacy.loc[legacy['mode']=='random18','shadow'].iloc[0]))
    return pd.DataFrame(rows)

def known(key,ref):
    tabs=[]
    for tag in ['100','150','200']:
        t=table(tag)
        tabs.append(Table(t.days,t.wins[[NAMES.index(ref),NAMES.index(key)]],t.den))
    return tabs

def run():
    p=argparse.ArgumentParser()
    p.add_argument('--reference',choices=NAMES,default='V122')
    inputs=p.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--oof',type=Path)
    inputs.add_argument('--replay',choices=NAMES)
    p.add_argument('--save',type=Path)
    a=p.parse_args()
    if a.oof:
        digest=sha256(a.oof.read_bytes()).hexdigest()
        tabs=candidate_tables(a.oof,a.reference)
        assert sha256(a.oof.read_bytes()).hexdigest()==digest
    else:
        tabs=known(a.replay,a.reference)
        digest='historical_replay_'+a.replay
    f=score(tabs,a.reference)
    print(f.round(6).to_string(index=False))
    if a.save:
        f['input']=digest
        f['created_utc']=datetime.now(timezone.utc).isoformat()
        for module in ['score_v134','geometry_v130','design_v129','risk_v128']:
            f[module+'_sha256']=sha256(Path(__file__).with_name(module+'.py').read_bytes()).hexdigest()
        f.to_csv(a.save,index=False,mode='x')
if __name__=='__main__':
    with threadpool_limits(1):run()


