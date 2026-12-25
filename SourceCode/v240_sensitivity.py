"""Descriptive only. Read frozen predictions, never refit or select."""
from rolling_v237 import pd,np,Path,SETS,flips
D=Path('Results/V240')
def diagnostic():
    rows=[];alerts=[];folds=[]
    for split in ['Train','Validation']:
        tr=split=='Train'
        pred=pd.read_csv(Path('Results/V237')/(split+'_pred.csv'))
        limits=pd.read_csv(Path('Results/V239')/(split+'_alarms.csv'))
        for k in SETS:
            t=pred[pred.start.isin(limits.start)&(pred.breadth>.2)].copy()
            t['threshold']=t.start.map(limits[limits.model==k].set_index('start').threshold)
            t['alert']=t[k]<=t.threshold
            t['event']=t.target<=.2
            t['split']=split;t['model']=k;t['forecast']=t[k]
            assert (t.alert&t.event).sum()==limits[limits.model==k].hits.sum()
            alerts.append(t[['split','start','date_enc','model','target','breadth','threshold','forecast','alert','event']])
        for v in [239,240]:
            a=pd.read_csv(Path(f'Results/V{v}')/(split+'_pred.csv'))
            for side,g in a.groupby('side'):
                for key in g.model.unique():
                    if key=='base':continue
                    base=g[g.model=='base'].set_index('day')
                    m=g[g.model==key].set_index('day')
                    gain=m.auc-base.auc
                    z=gain.groupby(m.start).mean()
                    for start,inc in z.items():
                        folds.append(dict(split=split,version=v,side=side,model=key,start=start,auc_gain=inc))
                    item=dict(split=split,version=v,side=side,model=key,n=gain.count(),positive=(gain>0).sum(),avg=gain.mean(),median=gain.median(),min_drop1=(gain.sum()-gain.max())/(gain.count()-1),min_drop3=(gain.sum()-gain.nlargest(3).sum())/(gain.count()-3),wins=(z>0).sum())
                    if tr:
                        item['min_drop_fold']=(z.sum()-z.max())/5
                        item['block_p_unadjusted']=flips(gain.fillna(0).values,10)
                    rows.append(item)
    pd.concat(alerts,ignore_index=True).to_csv(D/'all_warnings.csv',index=False)
    pd.DataFrame(folds).to_csv(D/'rank_folds.csv',index=False)
    a=pd.DataFrame(rows);a.to_csv(D/'rank_sensitivity.csv',index=False)
    print(a[a.side=='down'].round(7).to_string(index=False))
    print(pd.DataFrame(folds).query("side=='down' and (model=='extra' or model=='lag')").round(6).to_string(index=False))
if __name__=='__main__':diagnostic()
