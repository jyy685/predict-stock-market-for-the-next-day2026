"""Day-level add-ons. Never fit on Validation."""
from adjust_v167 import scan,diagnostics,pct,history,np,pd,Path,threadpool_limits
from mirror_v169 import panel
OUT=Path('Results/V170')
def change(f,o,days):
    assert min(days)>=o and o<=250
    u=pd.DataFrame({k:pct(f.loc[:o-2,k],f.loc[days,k]) for k in f},index=days)
    a=history().loc[days,'b'].between(.2,.8)
    return .15*pd.concat([u.mul(v,axis=0).add_suffix('.'+tag) for tag,v in [('mixed',a),('tail',~a)]],axis=1)
def run():
    f=panel().filter(regex='^(move[.]|equal$)')
    r=scan(f,change)
    r.to_csv(OUT/'folds.csv')
    print(r.round(6).to_string(),flush=True)
    keys=list(dict.fromkeys([*r.index[r.ok],r.gain.idxmax(),'equal.mixed','equal.tail']))
    a=diagnostics(f,keys,OUT,change)
    a.to_csv(OUT/'stress.csv')
    print(a.round(6).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()

