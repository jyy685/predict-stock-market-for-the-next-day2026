"""End-to-end attention over each trading day's set. No date or ticker embeddings."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits as bce

import shared_v47 as data
from shared_v47 import v

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NAMES = ["set","set_prior","off","off_prior"]
SEEDS = [42,117]
BS,EPOCHS = 8,6
CACHE = Path("outputs/v49")
OUT = Path("Results/V49")


class StockSet(nn.Module):
    def __init__(self,attention=True,prior=False):
        super().__init__()
        self.attention = attention
        self.enc = nn.Sequential(nn.Linear(52,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU())
        self.query = nn.Linear(32,4,bias=False)
        self.modulate = nn.Linear(4*32,64,bias=False)
        self.hidden = nn.Sequential(nn.Linear(36,24),nn.SiLU())
        self.output = nn.Linear(28,1)
        with torch.no_grad():
            self.output.weight[:,-4:] = torch.tensor([.4,.1,0.,0.]) if prior else 0.
            self.output.bias.fill_(-.2)

    def forward(self,x,market,mask):
        h = self.enc(x)
        if self.attention:
            att = self.query(h).masked_fill(~mask[:,:,None],-torch.inf).softmax(dim=1)
            summary = torch.bmm(att.transpose(1,2),h).flatten(1)
            scale,bias = self.modulate(summary).chunk(2,dim=1)
            h = (1+scale.tanh()[:,None,:])*h+bias[:,None,:]
        bg = market[:,None,:].expand(-1,h.shape[1],-1)
        features = self.hidden(torch.cat([h,bg],dim=-1))
        return self.output(torch.cat([features,bg],dim=-1)).squeeze(-1)


def loss(score,y,mask):
    count = mask.sum(1)
    raw = (bce(score,y,reduction="none")*mask).sum(1)/count
    centered = score-((score*mask).sum(1)/count)[:,None]
    positive,negative = y*mask,(1-y)*mask
    weight = .5*positive/positive.sum(1,keepdim=True)+.5*negative/negative.sum(1,keepdim=True)
    relative = (weight*bce(centered,y,reduction="none")).sum(1)
    return (raw+.5*relative).mean()


def tensors(keys,x):
    slices = data.blocks(keys)
    n = max(hi.stop-hi.start for hi in slices)
    a = np.zeros((len(slices),n,52),np.float32)
    valid = np.zeros((len(slices),n),bool)
    target = np.zeros((len(slices),n),np.float32)
    for t,sl in enumerate(slices):
        size = sl.stop-sl.start
        a[t,:size] = x[sl]
        valid[t,:size] = True
        target[t,:size] = keys.label.to_numpy()[sl]
        assert np.unique(target[t,:size]).size==2
    return tuple(torch.from_numpy(q).to(DEVICE) for q in (a,target,valid))


def train(origin,mode,seed,x,y,valid,market):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed+origin)
    net = StockSet(mode.startswith("set"),mode.endswith("prior")).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.03,fused=DEVICE=="cuda")
    n = origin-1
    assert x.shape[0]==n and y.shape[0]==n and market.shape[0]==n
    losses = []
    for _ in range(EPOCHS):
        order = torch.as_tensor(rng.permutation(n),device=DEVICE)
        total = torch.zeros((),device=DEVICE)
        for i in range(0,n,BS):
            idx = order[i:i+BS]
            mask = valid[idx]
            opt.zero_grad(set_to_none=True)
            value = loss(net(x[idx],market[idx],mask),y[idx],mask)
            value.backward()
            opt.step()
            total += value.detach()*len(idx)
        losses.append(float(total/n))
    assert np.isfinite(losses).all()
    return net.eval(),losses


@torch.no_grad()
def infer(net,x,market,valid):
    raw = torch.cat([net(x[i:i+BS],market[i:i+BS],valid[i:i+BS]) for i in range(0,len(x),BS)])
    return raw[valid].cpu().numpy().astype(float)


def run():
    torch.set_num_threads(3)
    OUT.mkdir(parents=True,exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    keys,day,inputs,_ = data.inputs()
    x,y,valid = tensors(keys,inputs)
    log = []
    nets = {}
    def predict(origin,first,last):
        n = origin-1
        assert first>=origin and last<=249
        z,_ = v.context(day.iloc[:n],day.loc[first:last])
        market = torch.as_tensor(z[:,1:],dtype=torch.float32,device=DEVICE)
        batch = slice(first,last+1)
        results = {}
        for mode in NAMES:
            out = []
            for seed in SEEDS:
                key = origin,mode,seed
                if key not in nets:
                    net,history = train(origin,mode,seed,x[:n],y[:n],valid[:n],market[:n])
                    nets[key] = net
                    torch.save(net.state_dict(),CACHE/f"{mode}_{origin}_{seed}.pt")
                    log.append(dict(origin=origin,fit_end=origin-2,mode=mode,seed=seed,device=DEVICE,
                                    **{f"loss_{j+1}":k for j,k in enumerate(history)}))
                out.append(infer(nets[key],x[batch],market[n:],valid[batch]))
            results[mode] = 1/(1+np.exp(-np.mean(out,axis=0)))
            np.save(CACHE/f"seeds_{mode}_{origin}_{first}.npy",np.stack(out))
        pd.DataFrame(log).to_csv(OUT/"training.csv",index=False,lineterminator="\n")
        return results
    print(DEVICE,flush=True)
    data.run_review(49,keys,predict,NAMES)


if __name__=="__main__":
    run()
