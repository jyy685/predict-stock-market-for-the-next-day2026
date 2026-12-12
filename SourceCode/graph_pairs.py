"""Run from repo root: python SourceCode/graph_pairs.py"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
import two_tower as tt

OUT = Path('outputs/graph_v3')
OUT.mkdir(parents=True, exist_ok=True)
REL = ['industry', 'shareholder', 'analyst']


def panel(split):
    keys = ['date_enc', 'Stk_enc']
    cols = keys + ['sample_id', *tt.DAILY, *tt.LAGS]
    if split != 'Test':
        cols.append('label')
    data = pd.read_parquet(split+'.parquet', columns=cols)
    net = pd.read_parquet('Features/network_features.parquet', columns=keys+tt.NET)
    data = data.merge(net, on=keys, how='left', validate='1:1')
    assert data.sh_deg.notna().all()
    return tt.add_row_features(data.sort_values(keys).reset_index(drop=True))


def cache_rows():
    train = panel('Train')
    cols = tt.row_feature_list(train)
    for first, last in [*tt.ROLLING_FOLDS, tt.OFFICIAL_FOLD, (275,292)]:
        print('Fit', first, flush=True)
        stop = min(first-2,249)
        models = tt.fit_row_tower(train[train.date_enc <= stop], cols, 'ranker_shallow')
        target = train if first < 250 else panel('Validation' if first==250 else 'Test')
        target = target[target.date_enc.between(first,249 if first==100 else last)]
        rank = tt.within_day_z(target, tt.score_rows(models,target,cols,'ranker_shallow'))
        result = target[['date_enc','sample_id']].copy()
        result['rank_z'] = rank
        if first < 275:
            result['label'] = target.label
        result.to_parquet(OUT/f'rows{first}.parquet', index=False)


def cache_graph():
    """Edge tail correlation vs independent degree-weighted endpoints."""
    graph = pq.ParquetFile('Relation.parquet', read_dictionary=['relation'])
    rows = []
    for split in ['Train','Validation','Test']:
        cols = ['date_enc','Stk_enc','feature011','feature013','feature014']
        if split != 'Test':
            cols.append('label')
        panel_df = pd.read_parquet(split+'.parquet', columns=cols)
        for day, g in panel_df.groupby('date_enc'):
            edges = graph.read_row_group(int(day))
            assert np.all(edges['date_enc'].to_numpy()==day)
            a,b = [edges[k].to_numpy() for k in ('Stk_enc1','Stk_enc2')]
            rel = edges['relation'].combine_chunks()
            codes = rel.indices.to_numpy()
            weights = edges['weight'].to_numpy().astype(float)
            x = g.feature013.to_numpy()
            keep = np.zeros(max(g.Stk_enc.max(),a.max(),b.max())+1,bool)
            keep[g.Stk_enc] = True
            ok = keep[a] & keep[b] & (a!=b)
            r = dict(day=int(day), n=len(g), pos=g.label.sum() if split!='Test' else np.nan,
                     chg_iqr=np.ptp(np.quantile(x,[.25,.75])),
                     turn_iqr=np.ptp(g.feature011.quantile([.25,.75]).values),
                     liq_sd=g.feature014.std())
            flags = np.zeros((2,len(keep)),bool)
            flags[:,g.Stk_enc] = [x<=np.quantile(x,.1),x>=np.quantile(x,.9)]
            for name in REL:
                mask = ok & (codes==rel.dictionary.to_pylist().index(name))
                u,v,w = a[mask],b[mask],weights[mask]
                total = w.sum()
                for tail,z in zip(['down','up'],flags):
                    i,j = z[u],z[v]
                    p = (w[i].sum()+w[j].sum())/(2*total)
                    assert 0 < p < 1
                    r[name+'_'+tail] = (w[i & j].sum()/total-p*p)/(p*(1-p))
            rows.append(r)
            if day%50==0:
                print('Graph', day,flush=True)
    pd.DataFrame(rows).set_index('day').to_csv(OUT/'daily.csv')


def scores(t,stop):
    fit = t.index[t.index<=stop]
    z = lambda c: tt.rank_normal(t[c],fit).to_numpy()
    disp = np.column_stack([z(c) for c in tt.DISPERSION])
    base = disp.mean(axis=1)
    out = {'baseline':base}
    pos = t.loc[fit,'pos'].to_numpy()
    neg = t.loc[fit,'n'].to_numpy()-pos
    counts = np.outer(pos,neg)
    np.fill_diagonal(counts,0)
    assert counts.sum()==pos.sum()*neg.sum()-pos@neg
    weights = counts/counts.sum()
    # The diagonal is constant with respect to any day-level score.
    def pair(x,offset=0):
        train = x[fit]
        def objective(b):
            s = train@b + offset
            gap = s[:,None]-s[None,:]
            loss = np.sum(weights*np.logaddexp(0,-gap))
            grad = weights*expit(-gap)
            return loss + .1*(b@b), train.T@(grad.sum(0)-grad.sum(1))+.2*b
        opt = minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
        if not opt.success:
            raise RuntimeError(opt.message)
        return x@opt.x
    def scale(s):
        return (s-s[fit].mean()) * base[fit].std()/max(s[fit].std(),1e-8)
    rate = pos/(pos+neg)
    ridge = np.linalg.solve(disp[fit].T@disp[fit]+100*np.eye(3),disp[fit].T@(rate-rate.mean()))
    out['ridge'] = scale(disp@ridge)
    out['pair'] = scale(pair(disp))
    tails = np.column_stack([z(r+'_'+tail) for r in REL for tail in ('down','up')])
    for key,graph in [('both',tails),('down',tails[:,::2]),('contrast',tails[:,::2]-tails[:,1::2])]:
        # Partial out the original factors before learning the network correction.
        design = np.column_stack([np.ones(len(t)),disp])
        residual = graph-design@np.linalg.lstsq(design[fit],graph[fit],rcond=None)[0]
        out[key] = scale(pair(np.column_stack([disp,residual])))
        out['anchored_'+key] = base + pair(residual,base[fit])
    return out


def evaluate():
    t = pd.read_csv(OUT/'daily.csv',index_col='day')
    t[list(tt.DISPERSION)] = reference_dispersion()
    assert np.array_equal(t.index,np.arange(293)) and t.pos.iloc[275:].isna().all()
    results = {}
    for first,last in [*tt.ROLLING_FOLDS,(150,249),tt.OFFICIAL_FOLD]:
        frozen = (first,last)==(150,249)
        origin = 100 if frozen else first
        df = pd.read_parquet(OUT/f'rows{origin}.parquet')
        df = df[df.date_enc.between(first,last)].reset_index(drop=True)
        d = df.date_enc.to_numpy()
        y = df.label.to_numpy()
        rank = df.rank_z.to_numpy()
        daily = np.mean([roc_auc_score(y[i],rank[i]) for i in df.groupby('date_enc').indices.values()])
        folds = {}
        candidates = scores(t,origin-2)
        scores_base = candidates['baseline']
        for key,s in candidates.items():
            for mix in ([1.] if key=='baseline' else [.25,1.]):
                level = (1-mix)*scores_base+mix*s
                for beta in [.05,.25]:
                    pred = level[d]+beta*rank
                    sparse = [roc_auc_score(y[m],pred[m]) for m in [(d-first)%12==j for j in range(12)]]
                    folds[f'{key}_{mix}_{beta}'] = [roc_auc_score(y,pred),np.mean(sparse),daily]
        results['frozen' if frozen else str(first)] = folds
    summary = {}
    for name in folds:
        a = np.array([results[str(i)][name] for i in [100,150,200]])
        summary[name] = [*a.mean(0)[:2],a[:,1].min(),results['frozen'][name][1],*folds[name][::2]]
    print(pd.DataFrame(summary).T.round(5))
    return results,summary


def reference_dispersion():
    frames = []
    for split in ['Train','Validation','Test']:
        df = pd.read_parquet(split+'.parquet',columns=['date_enc','Stk_enc',*tt.DAILY,*tt.LAGS])
        frames.append(tt.build_day_table(df.sort_values(['date_enc','Stk_enc']).reset_index(drop=True)))
    return pd.concat(frames)[list(tt.DISPERSION)]


def finish():
    import hashlib
    periods, summary = evaluate()
    choice = 'anchored_contrast_1.0_0.05'
    np.testing.assert_allclose(summary['baseline_1.0_0.25'],
        [.54917762,.56189513,.55062203,.54749720,.68410954,.50626076],atol=1e-6)
    t = pd.read_csv(OUT/'daily.csv',index_col='day')
    t[list(tt.DISPERSION)] = reference_dispersion()
    final = scores(t,249)['anchored_contrast']
    # Validation targets must never change the fitted model or test predictions.
    t.loc[250:274,'pos'] = 0
    np.testing.assert_array_equal(final,scores(t,249)['anchored_contrast'])
    test = pd.read_parquet(OUT/'rows275.parquet')
    test['label'] = expit(final[test.date_enc.to_numpy()]+.05*test.rank_z)
    template = Path('Submission_sample.csv')
    sub = pd.read_csv(template)[['sample_id']].merge(test[['sample_id','label']],how='left',validate='1:1')
    assert len(sub)==len(test)==57138 and sub.sample_id.is_unique
    path = OUT/'Submission.csv'
    sub.to_csv(path,index=False,float_format='%.12f')
    check = tt.validate_submission(pd.read_csv(path),template)
    check['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = dict(candidate=choice,online=None,submission=check,
                  summary_columns=['rolling','sparse','worst_sparse','frozen_sparse','validation','daily'],
                  period_columns=['pooled','sparse','daily'],summary=summary,periods=periods)
    Path('experiments/graph_pairs.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')


if __name__ == '__main__':
    cache_rows()
    cache_graph()
    finish()

