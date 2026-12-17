"""V52: change only the prior. Fit identical stock-cell and set networks."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import formula_v50 as f
import regime_v51 as gate
import reaction_v47 as cell
import shared_v47 as data
from shared_v47 import v

OUT,CACHE = Path("Results/V52"),Path("outputs/v52")
NAMES = ["five","regime","original","dispersion"]
ORIGINS = sorted(set(f.TRAIN[k][0] for k in f.WINDOWS))


def offsets(transfer,origin,first,last,day):
    n = origin-1
    assert origin<=first and n>=1
    ids = np.r_[np.arange(n),np.arange(first,last+1)]
    query = transfer.s.x.loc[ids]
    market,_ = v.context(day.iloc[:n],day.loc[first:last])
    forecast = transfer.predict(origin,query)
    base = market[:,1]+.25*market[:,2]
    np.testing.assert_allclose(forecast.B,base,atol=1e-12,rtol=0)
    diff = dict(five=forecast.five.to_numpy()-base,regime=forecast.regime.to_numpy()-base,
                original=np.zeros(len(ids)),dispersion=market[:,1]-base)
    return market,diff


def tabular(transfer,keys,day,x,z):
    y = keys.label.to_numpy(float)
    ranges = data.blocks(keys)
    xx,xy = np.zeros((720,7,7)),np.zeros((720,7))
    hist,states = [],{}
    for t,sl in enumerate(ranges[:max(ORIGINS)-1]):
        code = v.encode(z[sl,:10])
        hist.append(v.cell_counts(code,y[sl]))
        a,b = cell.centered(code,x[sl,-7:].astype(float),y[sl])
        xx += a
        xy += b
        if t+2 in ORIGINS:
            states[t+2] = np.linalg.solve(xx+(t+1)*.5*np.eye(7),xy[...,None])[...,0]
    w,rate = map(np.stack,zip(*hist))
    def pred(origin,first,last):
        n = origin-1
        design,delta = offsets(transfer,origin,first,last,day)
        scores = {k:[] for k in NAMES}
        # Within-day offsets are constant within every group, so the centered
        # seven-variable normal equations are identical for every offset.
        table = {k:cell.estimate(w[:n],rate[:n]-.1*delta[k][:n,None],design,n)+.1*delta[k][n:,None]
                 for k in NAMES}
        for i,t in enumerate(range(first,last+1)):
            sl = ranges[t]
            code = v.encode(z[sl,:10])
            phi = x[sl,-7:].astype(float)
            for k in NAMES:
                scores[k].append(cell.adjusted(table[k][i],states[origin],code,phi))
        return {k:np.concatenate(a) for k,a in scores.items()}
    return pred


def neural(transfer,keys,day,x,z):
    import torch
    import set_v49 as net
    torch.set_num_threads(3)
    features,y,mask = net.tensors(keys,x)
    nets = {}
    log = []

    class WithOffset(net.StockSet):
        def forward(self,a,market,valid):
            return super().forward(a,market[:,:4],valid)+market[:,4:5]

    def train(origin,mode,seed,market):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed+origin)
        model = WithOffset(True,True).to(net.DEVICE)
        opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.03,fused=net.DEVICE=="cuda")
        n = origin-1
        assert len(market)==n and n<=199
        history = []
        for _ in range(net.EPOCHS):
            order = torch.as_tensor(rng.permutation(n),device=net.DEVICE)
            total = torch.zeros((),device=net.DEVICE)
            for i in range(0,n,net.BS):
                idx = order[i:i+net.BS]
                opt.zero_grad(set_to_none=True)
                score = model(features[idx],market[idx],mask[idx])
                value = net.loss(score,y[idx],mask[idx])
                value.backward()
                opt.step()
                total += value.detach()*len(idx)
            history.append(float(total/n))
        assert np.isfinite(history).all()
        log.append(dict(origin=origin,end=n-1,seed=seed,mode=mode,device=net.DEVICE,
                        **{f"loss_{i+1}":a for i,a in enumerate(history)}))
        torch.save(model.state_dict(),CACHE/"net"/f"{mode}_{origin}_{seed}.pt")
        return model.eval()

    def predict(origin,first,last):
        n = origin-1
        design,delta = offsets(transfer,origin,first,last,day)
        sel = slice(first,last+1)
        scores = {}
        for mode in NAMES:
            market = torch.as_tensor(np.column_stack([design[:,1:],.4*delta[mode]]),
                                     dtype=torch.float32,device=net.DEVICE)
            runs = []
            for seed in net.SEEDS:
                key = (origin,mode,seed)
                if key not in nets:
                    nets[key] = train(origin,mode,seed,market[:n])
                runs.append(net.infer(nets[key],features[sel],market[n:],mask[sel]))
            np.save(CACHE/"net"/f"seeds_{mode}_{origin}_{first}.npy",np.stack(runs))
            scores[mode] = 1/(1+np.exp(-np.mean(runs,axis=0)))
        f.save(log,OUT/"net"/"training.csv")
        return scores
    return predict


def run(which):
    out,cache = OUT/which,CACHE/which
    for path in [out,cache]:
        path.mkdir(parents=True,exist_ok=True)
    raw,frame,y,n = f.inputs()
    keys,day,x,z = data.inputs()
    for k in ["sample_id","label","date_enc"]:
        np.testing.assert_array_equal(raw[k],keys[k])
    transfer = gate.Transfer(f.Search(frame,y,n))
    handler = tabular if which=="cells" else neural
    fn = handler(transfer,keys,day,x,z)
    checks = []
    def predict(origin,first,last):
        scores = fn(origin,first,last)
        version,name = (47,"within") if which=="cells" else (49,"set_prior")
        with np.load(f"outputs/v{version}/scores_{origin}_{first}.npz") as src:
            diff = float(np.max(np.abs(src[name]-scores["original"])))
        checks.append(dict(origin=origin,first=first,last=last,baseline_max_abs_error=diff))
        print(which,origin,first,"baseline delta",diff,flush=True)
        if not np.isfinite(diff) or (which=="cells" and diff>1e-10):
            raise ValueError("Prior implementation does not align")
        np.savez(cache/f"pred_{origin}_{first}.npz",**scores)
        f.save(checks,out/"reproduction.csv")
        return scores
    v.evaluate_windows(keys,predict,NAMES,out,cache)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("which",choices=["cells","net"])
    with threadpool_limits(limits=1):
        run(p.parse_args().which)
