"""Walk-forward fits. Invoke from the repository root after snapshots_v42."""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import snapshots_v42 as s
from net_v42 import Model,VARIANTS,EXTRA,loss

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = (42,117)
ENDS = {100:250,150:200,200:250,250:275}
BS = 6


def load(limit=275):
    data = {k:torch.as_tensor(np.asarray(v[:limit]),device="cpu").to(DEVICE)
            for k,v in s.files("r+").items()}
    data["valid"] = data["target"]>=0
    return data


def run_model(data,name,origin,seed,epochs=4,save=True):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed+origin)
    net = Model(name).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.03,fused=DEVICE=="cuda")
    stop = origin-1
    order = torch.arange(stop,device=DEVICE)
    def batch(idx):
        return net(*[data[k].index_select(0,idx) for k in
                     ("features","valid","edges","weights","perm")])

    log = []
    for epoch in range(epochs):
        net.train()
        shuffled = order[torch.tensor(rng.permutation(stop),device=DEVICE)]
        costs = []
        for idx in shuffled.split(BS):
            opt.zero_grad(set_to_none=True)
            score,_ = batch(idx)
            err = loss(score,data["target"].index_select(0,idx),net.loss_type)
            err.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            costs.append(err.detach())
        log.append(torch.stack(costs).mean().item())
    net.eval()
    with torch.no_grad():
        all_scores,weights = [],[]
        for idx in torch.arange(origin,ENDS[origin],device=DEVICE).split(BS):
            out,gate = batch(idx)
            all_scores.append(out)
            if gate is not None:
                valid = data["valid"].index_select(0,idx)
                weights.append((gate.view(len(idx),s.N,4)*valid.unsqueeze(-1)).sum(1)/valid.sum(1)[:,None])
        scores = torch.cat(all_scores).cpu().numpy()
        gates = torch.cat(weights).cpu().numpy() if weights else np.empty((0,4))
    assert np.isfinite(scores).all() and np.isfinite(log).all()
    if save:
        root = s.STORE/f"{name}_{origin}_{seed}"
        torch.save(net.state_dict(),str(root)+".pt")
        np.savez(str(root)+".npz",scores=scores,gates=gates,loss=log,fit_max=stop-1)
    return log


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models",nargs="+",default=list(VARIANTS),choices=[*VARIANTS,*EXTRA])
    parser.add_argument("--extra",action="store_true")
    parser.add_argument("--origins",nargs="+",type=int,choices=list(ENDS),default=list(ENDS))
    parser.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS))
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.__version__,DEVICE,flush=True)
    data = load(max(ENDS[t] for t in args.origins))
    for model in (EXTRA if args.extra else args.models):
        for seed in args.seeds:
            for origin in args.origins:
                stem = s.STORE/f"{model}_{origin}_{seed}"
                if args.resume and stem.with_suffix(".npz").exists() and stem.with_suffix(".pt").exists():
                    continue
                begin = time.time()
                stats = run_model(data,model,origin,seed)
                print(model,seed,origin,np.round(stats,5),"sec",round(time.time()-begin,2),
                      "MB",round(torch.cuda.max_memory_allocated()/1e6),flush=True)
