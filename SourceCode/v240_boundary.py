"""Boundary fix for V240 only. Verify continuity before joining yesterday's graph."""
import yesterday_v240 as run240
from yesterday_v240 import pd,sys,threadpool_limits,D
from hashlib import sha256
from pathlib import Path
def verify():
    cols=['Stk_enc','date_enc','label']+['up_lag'+str(i) for i in range(5)]
    a=pd.concat([pd.read_parquet(k+'.parquet',columns=cols) for k in ['Train','Validation']])
    b=a.merge(a.assign(date_enc=a.date_enc+1),on=['date_enc','Stk_enc'],validate='1:1')
    matches=pd.DataFrame({**{str(i):b[f'up_lag{i+1}_x']==b[f'up_lag{i}_y'] for i in range(4)},'label':b.label_y==b.up_lag0_x,'day':b.date_enc})
    daily=matches.groupby('day').mean()
    assert daily.index[daily.min(axis=1)<1].tolist()==[250]
    daily['pairs']=matches.groupby('day').size()
    daily.to_csv(D/'boundary_audit.csv')
    print(daily.loc[[249,250,251]].to_string(),flush=True)
if __name__=='__main__':
    assert sys.argv[1]=='Validation'
    verify()
    original=run240.load
    def skip_boundary(split):
        a=original(split)
        return a[a.day!=250] if split=='Validation' else a
    # Keep day 250's nodes and edges in hist as the previous graph for day 251.
    run240.load=skip_boundary
    (D/'boundary_fix.sha256').write_text(sha256(Path(__file__).read_bytes()).hexdigest())
    with threadpool_limits(1):run240.run('Validation')
