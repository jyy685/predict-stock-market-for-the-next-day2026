"""Correct the part of the center difference above a historical noise scale."""
from stress_v183 import inputs,metrics,pd,np,Path,threadpool_limits
D=Path('Results/V184')
def compute(s,n):
    x=s.V174;d=x-s.anchor
    sd=d.iloc[:n].std()
    q=dict(V174=x,all=s['all'],high=s.high)
    for k,w in dict(soft=(1-sd/abs(d).clip(lower=sd)),smooth=d*d/(d*d+sd**2)).items():
        for name in ['all','high','two_fields','continuous_high_down']:
            q[k+'_'+name]=x+w*(s[name]-x)
    return pd.DataFrame(q)
def run():
    s,l=inputs()
    m=metrics(compute(s,49),l);m.to_csv(D/'fixed.csv')
    f={}
    for n in [49,74,85,99,120,124,149,174,180,199,249]:
        f[n]=metrics(compute(s,n),l)
    r=m[['farTr','far','cross','valHigher','shift','extTr']].copy()
    for k,n in dict(f75=74,f100=99,f125=124,f150=149,f175=174,f200=199,w90=85,w125=120,w190=180,val=249,extVa=249,last75=99).items():r[k]=f[n][k]
    r['main']=r[['f100','f150','f200']].mean(axis=1)
    r['off']=r[['f75','f125','f175']].mean(axis=1)
    t=r[['f100','f150','f200']];t=t-t.loc['V174']
    r['drop']=(t.sum(axis=1)-t.max(axis=1))/2
    r.to_csv(D/'rolling.csv')
    print(r[['f100','f150','f200','main','drop','off','farTr','cross','val','extTr','extVa','valHigher']].round(4).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()
