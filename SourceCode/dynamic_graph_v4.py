"""Daily snapshot GNN. Run python -B SourceCode/dynamic_graph_v4.py at repo root."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from scipy.special import expit
from sklearn.metrics import roc_auc_score as auc
import graph_pairs as gp
import two_tower as tt

OUT = Path('outputs/graph_v4')
OUT.mkdir(exist_ok=True,parents=True)
K = 8
SEEDS = [41, 73, 109]


def load():
    blocks = []
    for name in ('Train','Validation','Test'):
        cols = ['date_enc','Stk_enc','sample_id',*tt.DAILY,*tt.LAGS]
        blocks.append(pd.read_parquet(name+'.parquet',columns=cols+(['label'] if name!='Test' else [])))
    df = pd.concat(blocks).sort_values(['date_enc','Stk_enc']).reset_index(drop=True)
    assert not df.duplicated(['date_enc','Stk_enc']).any()
    assert df.label.notna().equals(df.date_enc.lt(275))
    return df


def sample(df):
    """Systematic probability-proportional sampling with replacement per node and relation."""
    pf = pq.ParquetFile('Relation.parquet',read_dictionary=['relation'])
    rng = np.random.default_rng(20261213)
    idx = np.full((len(df),3,K),-1,np.int32)
    for day,g in df.groupby('date_enc'):
        e = pf.read_row_group(int(day))
        assert np.all(e['date_enc'].to_numpy()==day)
        ids = pd.Index(g.Stk_enc)
        a,b = [ids.get_indexer(e[k].to_numpy()) for k in ('Stk_enc1','Stk_enc2')]
        rel = e['relation'].combine_chunks()
        w = e['weight'].to_numpy().astype(float)
        for j,name in enumerate(gp.REL):
            m = (rel.indices.to_numpy()==rel.dictionary.to_pylist().index(name)) & (a>=0)&(b>=0)&(a!=b)&(w>0)
            mat = csr_matrix((w[m],(a[m],b[m])),shape=(len(g),len(g)))
            mat = (mat+mat.T).tocsr()
            mat.sort_indices()
            cdf = np.r_[0.,mat.data.cumsum()]
            lo = cdf[mat.indptr[:-1]]
            mass = np.diff(cdf[mat.indptr])
            valid = mass>0
            q = lo[:,None]+mass[:,None]*(rng.random((len(g),1))+np.arange(K))/K
            dest = mat.indices[np.searchsorted(cdf,q[valid],side='right')-1]
            assert np.all(dest!=np.flatnonzero(valid)[:,None])
            idx[g.index.to_numpy()[valid],j] = g.index.to_numpy()[dest]
        if day%50==0:
            print('sampled',day,flush=True)
    dates = df.date_enc.to_numpy()
    assert ((idx<0)|(dates[idx]==dates[:,None,None])).all()
    np.save(OUT/'neighbors.npy',idx)


import torch
from torch import nn
from torch.nn import functional as F

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(4)
EPOCHS = 4


class SnapshotNet(nn.Module):
    """Relation-specific graph attention with a causal five-session state."""
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.encoder = nn.Sequential(nn.Linear(17,24),nn.SiLU(),nn.Linear(24,12))
        self.query = nn.Linear(12,3*12)
        self.key = nn.Linear(12,12)
        self.gate = nn.Linear(12,3)
        self.head = nn.Sequential(nn.Linear(48,24),nn.SiLU(),nn.Dropout(.15),nn.Linear(24,1))

    def forward(self,x,edges):
        h = self.encoder(x)
        if self.mode=='node':
            msg = h.new_zeros(len(h),36)
        else:
            # Each batch holds complete days. -1 indicates a missing relation.
            mask = edges[:,:,0]>=0
            ix = edges.clamp_min(0)
            nbr = h[ix]
            if self.mode=='dynamic':
                query = self.query(h).view(-1,3,1,12)
                logits = (query*self.key(h)[ix]).sum(-1)/12**.5
                msg = (logits.softmax(-1).unsqueeze(-1)*nbr).sum(2)
                msg = msg * (3*self.gate(h).softmax(-1)).unsqueeze(-1)
            else:
                msg = nbr.mean(2)
            msg = (msg*mask.unsqueeze(-1)).flatten(1)
        return self.head(torch.cat([h,msg],1)).squeeze(1)


def tensors(df):
    x = df[tt.DAILY].to_numpy('float32').clip(-5,5)
    flags = df[tt.LAGS].to_numpy()
    x = np.column_stack([x,np.sign(flags*2.-1)*(flags>=0),flags<0]).astype('float32')
    assert np.isfinite(x).all()
    target = df.label - df.groupby('date_enc').label.transform('mean')
    edges = np.load(OUT/'neighbors.npy')
    assert edges.shape==(len(df),3,K)
    bounds = np.r_[0,df.groupby('date_enc').size().cumsum().to_numpy()]
    return (torch.tensor(x,device=DEVICE),torch.tensor(edges,device=DEVICE),
            torch.tensor(target.to_numpy('float32'),device=DEVICE),bounds)


def predict(data, origin, mode, seed):
    x,edges,y,bounds = data
    stop = min(origin-1,250)  # exclusive, purge one day
    end = {100:250,150:200,200:250,250:275,275:293}[origin]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SnapshotNet(mode).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.03)

    def batch(i,j):
        a,b = bounds[i],bounds[j]
        local = edges[a:b]
        return model(x[a:b],torch.where(local<0,-1,local-int(a)))

    for epoch in range(EPOCHS):
        model.train()
        for i in rng.permutation(np.arange(0,stop,6)):
            j = min(i+6,stop)
            optimizer.zero_grad(set_to_none=True)
            pred = batch(i,j)
            loss = F.mse_loss(pred,y[bounds[i]:bounds[j]])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
    model.eval()
    if origin==275:
        torch.save(model.state_dict(),OUT/f'{mode}_{seed}.pt')
    with torch.no_grad():
        return torch.cat([batch(i,min(i+6,end)) for i in range(origin,end,6)]).cpu().numpy()


def train(df):
    data = tensors(df)
    print(DEVICE,torch.__version__,flush=True)
    for origin in [100,150,200,250,275]:
        for mode in (['dynamic','node'] if origin==275 else ['dynamic','fixed','node']):
            arr = np.stack([predict(data,origin,mode,s) for s in SEEDS])
            assert np.isfinite(arr).all()
            np.save(OUT/f'{mode}{origin}.npy',arr)
            print(origin,mode,arr.shape,flush=True)


def components(df, daily, origin):
    rows = pd.read_parquet(gp.OUT/f'rows{origin}.parquet')
    sub = df[df.date_enc.between(origin,rows.date_enc.max())].reset_index(drop=True)
    assert rows.sample_id.equals(sub.sample_id)
    if origin<275:
        np.testing.assert_array_equal(rows.label,sub.label)
    fit = daily.index[daily.index<=min(249,origin-2)]
    level = sum(tt.rank_normal(daily[c],fit) for c in tt.DISPERSION)/3
    base = level.loc[rows.date_enc].to_numpy()
    rank = rows.rank_z.to_numpy()
    modes = ['dynamic','node'] if origin==275 else ['dynamic','fixed','node']
    scores = {'baseline':base+.25*rank,'low_beta':base+.05*rank}
    for mode in modes:
        neural = np.load(OUT/f'{mode}{origin}.npy').mean(0).astype(float)
        z = tt.within_day_z(rows,neural)
        for alpha in [.25,.5,1.]:
            blended = tt.within_day_z(rows,(1-alpha)*rank+alpha*z)
            for beta in [.05,.25]:
                scores[f'{mode}_{alpha}_{beta}'] = base+beta*blended
    # Difference between matched GNN and node-only ensemble predictions.
    delta = np.load(OUT/f'dynamic{origin}.npy')-np.load(OUT/f'node{origin}.npy')
    z = tt.within_day_z(rows,delta.mean(0).astype(float))
    for alpha in [.1,.25,.5]:
        corrected = tt.within_day_z(rows,rank+alpha*z)
        for beta in [.05,.25]:
            scores[f'delta_{alpha}_{beta}'] = base+beta*corrected
    return rows,scores


def metrics(d,y,pred):
    groups = [np.flatnonzero(d==i) for i in np.unique(d)]
    by_day = [auc(y[i],pred[i]) for i in groups]
    sparse = [auc(y[m],pred[m]) for m in [(d-d.min())%12==j for j in range(12)]]
    return dict(pooled=auc(y,pred),daily=np.mean(by_day),sparse=np.mean(sparse),daily_values=by_day)


def evaluate(df):
    daily = gp.reference_dispersion()
    folds = {}
    def evaluate_period(origin):
        rows,scores = components(df,daily,origin)
        for name,end in [(str(origin),origin+49),('frozen',249)] if origin==100 else [(str(origin),274)]:
            m = rows.date_enc.to_numpy()<=end
            if name=='frozen':
                m &= rows.date_enc.to_numpy()>=150
            folds[name] = {k:metrics(rows.date_enc.to_numpy()[m],rows.label.to_numpy()[m],v[m])
                           for k,v in scores.items()}
    for origin in (100,150,200):
        evaluate_period(origin)
    summary = {}
    for name in folds['100']:
        rows = [folds[str(i)][name] for i in (100,150,200)]
        s = {k:np.mean([a[k] for a in rows]) for k in ['pooled','sparse','daily']}
        s['worst_sparse'] = min(a['sparse'] for a in rows)
        s['frozen_sparse'] = folds['frozen'][name]['sparse']
        summary[name] = s
    # Balanced rolling selection, never inspect validation to set weights.
    def utility(name):
        s = summary[name]
        return .35*s['sparse']+.25*s['pooled']+.2*s['daily']+.2*s['worst_sparse']
    choice = max((n for n in summary if n.startswith(('dynamic_', 'delta_'))),key=utility)
    print('Selected:',choice,flush=True)
    evaluate_period(250)
    for name,s in summary.items():
        for k in ['pooled','daily']:
            s['val_'+k] = folds['250'][name][k]
    np.testing.assert_allclose(list(summary['baseline'].values()),
        [.54917762,.56189513,summary['baseline']['daily'],.55062203,.54749720,.68410954,.50626076],atol=1e-6)
    print(pd.DataFrame(summary).T.round(6).to_string(),flush=True)
    rows,scores = components(df,daily,275)
    template = Path('Submission_sample.csv')
    rows['label'] = expit(scores[choice])
    sub = pd.read_csv(template)[['sample_id']].merge(rows[['sample_id','label']],how='left',validate='1:1')
    assert len(sub)==len(rows)==57138 and sub.sample_id.is_unique
    path = OUT/'Submission.csv'
    sub.to_csv(path,index=False,float_format='%.12f')
    check = tt.validate_submission(pd.read_csv(path),template)
    check['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = dict(selected=choice,online=None,submission=check,summary=summary,periods=folds,
                  settings=dict(torch=torch.__version__,device=DEVICE,k=K,seeds=SEEDS,epochs=EPOCHS,
                                selection='0.35 sparse + 0.25 pooled + 0.20 daily + 0.20 worst_sparse; rolling only, dynamic and delta candidates'))
    Path('experiments/dynamic_graph_v4.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    gp.cache_rows()
    df = load()
    sample(df)
    train(df)
    evaluate(df)

