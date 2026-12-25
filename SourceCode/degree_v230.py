"""Post hoc depth of coverage controls. Train and Validation only."""
from review_v227 import selected,inputs,np,pd,Path,pct,draw,auc,matrix,threadpool_limits,TRAIN,fit,expit
from edges_v228 import snapshots,valid,pq
from scipy.stats import rankdata
from itertools import combinations
D=Path('Results/V230')
def factors():
    rel=pq.ParquetFile('Relation.parquet',read_dictionary=['relation'])
    rows=[]
    for split in ['Train','Validation']:
        a=snapshots(split)
        cols=['up_lag'+str(i) for i in range(5)]
        for day,g in a[valid(a)&(a[cols]>=0).all(axis=1)].groupby('date_enc'):
            assert 0<=day<275
            e=rel.read_row_group(int(day),columns=['date_enc','relation','Stk_enc1','Stk_enc2'],use_threads=False)
            assert (e['date_enc'].to_numpy()==day).all()
            rels=e['relation'].combine_chunks()
            sel=rels.indices.to_numpy()==rels.dictionary.to_pylist().index('analyst')
            ix=pd.Index(g.Stk_enc)
            i,j=[ix.get_indexer(e[c].to_numpy()[sel]) for c in ['Stk_enc1','Stk_enc2']]
            mask=(i>=0)&(j>=0)
            deg=np.bincount(np.r_[i[mask],j[mask]],minlength=len(g))
            m,t=[(rankdata(g[k])-.5)/len(g) for k in ['feature012','feature011']]
            b=(m*10).astype(int)*10+(10*t).astype(int)
            pred=(np.bincount(b,weights=deg)/np.bincount(b).clip(1))[b]
            lag=g[cols].to_numpy(float);mean=lag.mean(0)
            x=(lag-mean)/np.sqrt((mean*(1-mean)).clip(.0001))
            l,r,w=g[['v_bounce','v_pullback','v_range']].to_numpy(float).T
            loc=(l-r)/np.maximum(w,1.5e-5);loc-=loc.mean()
            out=dict(day=day,fit=1-np.var(deg-pred)/np.var(deg))
            for key,q in [('simple',deg),('size',m),('turn',t),('between',pred),('within',deg-pred)]:
                v=q/q.sum() if key!='within' else q/deg.sum()
                bias=(v@x)**2
                out[key]=(bias[0]-bias[1:].mean())*np.sign(v@loc)
                out[key+'_loc']=v@loc
            rows.append(out)
    u=pd.DataFrame(rows).set_index('day')
    u.to_csv(D/'factors.csv')
    return u
def run():
    u=factors();db=inputs(True)
    e=pd.read_csv('Results/V228/analyst.csv',index_col=0)
    np.testing.assert_allclose(u.simple_loc,e.late,rtol=0,atol=1.e-12)
    u['degree']=e.degree*np.sign(e.late)
    print(u[['degree','simple','size','turn','between','within']].corr().round(4),u.fit.mean(),flush=True)
    days=[];windows=[];stress=[];drops=[];cal=[];past=[];ev=[]
    w=.5/np.sqrt(db[0][0].n.values-1)
    cases={k:w*pct(u[k]) for k in ['degree','simple','size','turn','between','within']}
    ref=pd.read_csv('Results/V229/summary.csv',index_col=0)
    for tag in TRAIN+['offset_225','validation']:
        d,j,y,l,p,den,b,r,m=selected(db,tag)
        scores={k:m[k] for k in ['V216','V224','V224_net']}
        scores.update({key:m['V224']+v for key,v in cases.items()})
        for k,base in [('V216',m['V216']),('V223',m['V223']),('half',(m['V223']+m['V224'])/2)]:
            scores[k+'_degree']=base+cases['degree']
        if tag in TRAIN[:3]+['validation']:
            past.append(pd.DataFrame(dict(day=d[j],y=y,**{k:s[d][j]+l for k,s in scores.items()})))
        if tag=='early':samples={k:draw(np.ones(225),k,16384,227+k,g=12) for k in [5,18]}
        if tag=='validation':
            comb=[(t,) for t in d]+list(combinations(d,2))
            pick=np.array([~np.isin(d,z) for z in comb],float)
            def sums(A):return ((pick@A)*pick).sum(1)
        baseline=matrix(m['V224'][d][j]+l,y,b,p)
        for k,s in scores.items():
            a=s[d][j]+l
            T=matrix(a,y,b,p)
            if k=='V216':base=T
            if k=='V224':np.testing.assert_array_equal(T,baseline)
            q=auc(T,den)
            if k in ['V216','V224','V224_net','degree']:assert abs(q-ref.at[k,tag])<1.e-11
            windows.append(dict(name=k,tag=tag,auc=q))
            if tag in ['early','validation']:
                mask=np.outer(r>=.8,r<=.2);mask=mask|mask.T
                if tag=='early':mask&=np.outer(d<250,d<250)&(abs(d[:,None]-d)>=12)
                ev.append(dict(name=k,tag=tag,conditional=auc(T,den,mask)))
            if tag=='early':
                for num,ix in samples.items():
                    def sub(A):return A[ix[:,:,None],ix[:,None,:]].sum((1,2))
                    gain=sub(T-base)/sub(den)
                    if num==5:gain=gain[(sub(base)/sub(den))>=.65]
                    stress.append(dict(name=k,k=num,mean=gain.mean(),win=(gain>0).mean(),drop=(gain<-.01).mean(),p05=np.quantile(gain,.05)))
            if tag=='validation':
                for z,val,comp in zip(comb,sums(T-base)/sums(den),sums(T-baseline)/sums(den)):
                    drops.append(dict(name=k,count=len(z),removed='-'.join(map(str,z)),vs216=val,vs224=comp))
    win=pd.DataFrame(windows).pivot(index='name',columns='tag',values='auc')
    win['main']=win[TRAIN[:3]].mean(1);win['off']=win[TRAIN[3:6]].mean(1)
    win.to_csv(D/'windows.csv')
    risk=pd.DataFrame(stress);risk.to_csv(D/'stress.csv',index=False)
    leave=pd.DataFrame(drops);leave.to_csv(D/'deletion.csv',index=False)
    df=pd.concat(past);tr=df[df.day<=248];va=df[df.day>=250]
    for k in scores:
        h,a=fit(tr[k].values,tr.y.values);assert a>0
        q=expit(h+a*va[k]);gt=va.groupby('day').y.mean()
        prob=q.groupby(va.day).mean()
        cal.append(dict(name=k,intercept=h,slope=a,avg=prob.mean(),up=((prob>=.5)&(gt>=.8)).sum(),down=((prob<.5)&(gt<=.2)).sum(),hits=((prob>=.5)==(gt>=.5)).sum(),brier=((q-va.y)**2).mean()))
        for day in gt.index:days.append(dict(name=k,day=day,y=gt[day],prob=prob[day]))
    pd.DataFrame(days).to_csv(D/'perday.csv',index=False)
    t=win[['main','off','frozen','validation']].join(pd.DataFrame(cal).set_index('name')).join(pd.DataFrame(ev).pivot(index='name',columns='tag',values='conditional').add_prefix('ext_'))
    for k in [1,2]:
        sub=leave[leave['count']==k].groupby('name').vs216
        t['min'+str(k)]=sub.min();t['win'+str(k)]=sub.apply(lambda x:(x>0).sum())
    t['avg5']=risk[risk.k==5].set_index('name')['mean']
    t['win18']=risk[risk.k==18].set_index('name').win
    t.to_csv(D/'summary.csv')
    print(t[['main','off','validation','up','down','hits','ext_validation','min1','min2','win2','avg5','win18']].round(5).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()

