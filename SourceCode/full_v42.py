"""Replay the sampled checkpoints over every relation edge of the evaluation days."""
import math
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

import snapshots_v42 as s
from net_v42 import Model
from train_v42 import DEVICE, ENDS, SEEDS, load

NAMES = ["B","C","D","E","F","G","G_joint"]


class Complete:
    def __init__(self,edges,device):
        self.edges = [(torch.as_tensor(i,device=device,dtype=torch.long),
                       torch.as_tensor(j,device=device,dtype=torch.long),
                       torch.as_tensor(w,device=device,dtype=torch.float32).log1p())
                      for i,j,w in edges]

    def __call__(self,step,v,q,k):
        # Row-wise exact attention via scatter sum. Max is over all edges of
        # a recipient for flat attention, per edge type for typed attention.
        n = len(v)
        rcount = 3 if step.typed else 1
        den = v.new_zeros(n*rcount)
        val = v.new_zeros(n*rcount,v.size(1))
        mx = v.new_full((n*rcount,),-torch.inf)
        logits = []
        for r,(i,j,w) in enumerate(self.edges):
            at = r if step.typed else 0
            row = rcount*i+at
            if step.attend:
                z = (q[:,at].index_select(0,i)*k.index_select(0,j)).sum(-1)/math.sqrt(v.shape[-1])
                z = z+step.beta[at]*w
                mx.scatter_reduce_(0,row,z,reduce="amax")
            else:
                z = torch.ones_like(w)
            logits.append((row,j,z))
        for row,j,z in logits:
            alpha = (z-mx.index_select(0,row)).exp() if step.attend else z
            den.index_add_(0,row,alpha)
            val.index_add_(0,row,alpha[:,None]*v.index_select(0,j))
        return (val/den[:,None].clamp_min(1e-12)).view(n,rcount,-1),den.view(n,rcount)>0


@torch.no_grad()
def run():
    dest = s.STORE/"full"
    dest.mkdir(exist_ok=True)
    nets,scored = {},{}
    for name in NAMES:
        for origin,last in ENDS.items():
            for seed in SEEDS:
                key = (name,origin,seed)
                checkpoint = s.STORE/f"{name}_{origin}_{seed}.pt"
                net = Model(name)
                net.load_state_dict(torch.load(checkpoint,weights_only=True,map_location="cpu"))
                nets[key] = net.to(DEVICE).eval()
                scored[key] = torch.empty((last-origin,s.N),device=DEVICE)
    data = load()
    rel = pq.ParquetFile("Relation.parquet",read_dictionary=["relation"])
    panels = [pq.ParquetFile(name+".parquet") for name in ("Train","Validation")]
    begin = time.time()
    for t in range(100,275):
        ids = pd.Index(np.sort(panels[int(t>=250)].read_row_group(t%250,columns=["Stk_enc"])["Stk_enc"].to_numpy()))
        whole = Complete(s.read_edges(rel,t,ids),DEVICE)
        x,mask = data["features"][t:t+1],data["valid"][t:t+1]
        for key,net in nets.items():
            name,origin,seed = key
            if origin<=t<ENDS[origin]:
                scores,_ = net(x,mask,None,None,None,full=whole)
                scored[key][t-origin] = scores[0]
        if (t+1)%25==0:
            if DEVICE=="cuda":
                torch.cuda.synchronize()
            print(t,round(time.time()-begin,1),flush=True)
    for (name,origin,seed),raw in scored.items():
        arr = raw.cpu().numpy()
        assert np.isfinite(arr).all()
        np.savez(dest/f"{name}_{origin}_{seed}.npz",scores=arr,fit_max=origin-2)


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = True
    run()
