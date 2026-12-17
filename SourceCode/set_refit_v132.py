"""Reproduce V49 and its attention-off control on historical periods only."""
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from set_v49 import train,infer,tensors,DEVICE,SEEDS,data,v
from review_v131 import CACHE

def run():
    torch.set_num_threads(3)
    tr,day,x,_=data.inputs()
    va,vd,vx,_=data.inputs("Validation")
    a,y,mask=tensors(tr,x)
    # Only collect inference features and masks from the validation partition.
    sl=data.blocks(va)
    n=max(i.stop-i.start for i in sl)
    raw=np.zeros((len(sl),n,52),np.float32)
    sel=np.zeros((len(sl),n),bool)
    for i,j in enumerate(sl):
        raw[i,:len(vx[j])]=vx[j]
        sel[i,:len(vx[j])]=True
    av,mv=[torch.from_numpy(t).to(DEVICE) for t in (raw,sel)]
    for origin,end in [(100,149),(50,274),(250,274)]:
        hist=day.iloc[:origin-1]
        future=pd.concat([day,vd]).loc[origin:end]
        design,_=v.context(hist,future)
        market=torch.as_tensor(design[:,1:],dtype=torch.float32,device=DEVICE)
        preds={}
        for mode in ['set_prior','off_prior']:
            outs=[]
            for seed in SEEDS:
                t=origin-1
                net,_=train(origin,mode,seed,a[:t],y[:t],mask[:t],market[:t])
                pieces=[]
                if origin<250:
                    stop=min(250,end+1)
                    pieces.append(infer(net,a[origin:stop],market[t:t+stop-origin],mask[origin:stop]))
                if end>249:pieces.append(infer(net,av,market[-25:],mv))
                outs.append(np.concatenate(pieces))
            pred=1/(1+np.exp(-np.mean(outs,axis=0)))
            if origin==100:
                ref=np.load('outputs/v49/scores_100_100.npz')[mode]
                print('check',mode,abs(pred-ref).max(),flush=True)
                np.testing.assert_allclose(pred,ref,rtol=0,atol=2e-5)
            preds[mode]=pred
            print(origin,mode,len(pred),DEVICE,flush=True)
        np.savez(CACHE/f'set_{origin}.npz',**preds)
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):run()

