"""V51: can an observable regime predict which prior will lose less?"""
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

import formula_v50 as f
from uncertainty_v44 import loss

OUT = Path("Results/V51")
NAMES = ["reversal_calm","reversal_extreme","trend_calm","trend_extreme"]


def state(x):
    return 2*(x.persistence.to_numpy()>0).astype(int)+(np.abs(x.breadth.to_numpy()-.5)>=.20).astype(int)


def grouped(values,labels):
    return np.bincount(labels,weights=values,minlength=4)/(np.bincount(labels,minlength=4)+20.)


class Transfer:
    def __init__(self,search):
        self.s = search

    @lru_cache(maxsize=None)
    def learn(self,origin):
        # No teacher labels from after the outer training cutoff enter these estimates.
        records = []
        for a in range(60,origin-1,15):
            b = min(origin-1,a+15)
            if b-a<2:
                continue
            x = self.s.x.iloc[a:b]
            p = self.s.predict(a,x)
            y = self.s.y[a:b]
            records.append(pd.DataFrame(dict(date_enc=x.index,trained_to=a-2,state=state(x),
                         old_loss=loss(p.B.to_numpy(),y),new_loss=loss(p.five.to_numpy(),y))))
        all_days = pd.concat(records,ignore_index=True)
        assert ((all_days.trained_to<=all_days.date_enc-2)&(all_days.date_enc<=origin-2)).all()
        states = all_days.state.to_numpy()
        diff = (all_days.old_loss-all_days.new_loss).to_numpy()
        stratified = grouped(diff,states)
        global_weight = expit(diff.sum()/(len(diff)+20)/.01)
        base_risk = all_days.old_loss.mean()
        risk = base_risk+grouped(all_days.old_loss.to_numpy()-base_risk,states)
        rng = np.random.default_rng(511216+origin)
        null = np.stack([expit(grouped(diff,rng.permutation(states))/.01) for _ in range(24)])
        return expit(stratified/.01),global_weight,null,risk,all_days

    def predict(self,origin,x,permutations=False):
        p = self.s.predict(origin,x)
        w,g,null,_,_ = self.learn(origin)
        z = state(x)
        gap = p.five-p.B
        table = pd.DataFrame(dict(B=p.B,five=p.five,half=p.B+.5*gap,shared=p.B+g*gap,
                                  regime=p.B+w[z]*gap),index=x.index)
        if permutations:
            for k,u in enumerate(null):
                table[f"random{k}"] = p.B+u[z]*gap
        return table


def run():
    keys,x,y,n = f.inputs()
    transfer = Transfer(f.Search(x,y,n))
    summary,history,days = [],[],[]
    for period in f.WINDOWS:
        origin,a,b = f.TRAIN[period]
        w,g,null,risk,prior = transfer.learn(origin)
        history.append(prior.assign(period=period))
        z = state(x.loc[a:b])
        scores = transfer.predict(origin,x.loc[a:b])
        outcome = y[a:b+1]
        base = loss(scores.B.to_numpy(),outcome)
        alt = loss(scores.five.to_numpy(),outcome)
        combined = loss(scores.regime.to_numpy(),outcome)
        days.append(pd.DataFrame(dict(period=period,date_enc=np.arange(a,b+1),group=np.array(NAMES)[z],
                                     weight=w[z],old=base,new=alt,adjusted=combined,
                                     risk=risk[z],high_risk=risk[z]>prior.old_loss.mean())))
        for i,name in enumerate(NAMES):
            take = z==i
            train = prior[prior.state==i]
            if not take.any():
                continue
            summary.append(dict(period=period,group=name,train_days=len(train),days=take.sum(),
                                old_train=train.old_loss.mean(),new_train=train.new_loss.mean(),
                                weight=w[i],global_weight=g,old=base[take].mean(),new=alt[take].mean(),
                                adjusted=combined[take].mean(),risk_estimate=risk[i]))
    f.save(pd.concat(history),OUT/"inner.csv")
    f.save(summary,OUT/"states.csv")
    future = pd.concat(days)
    f.save(future,OUT/"risk.csv")
    main = future[future.period.isin(f.PRIMARY)].copy()
    main["prefer_new"] = main.weight>.5
    for col in ["group","high_risk","prefer_new"]:
        a = main.groupby(col).agg(days=("date_enc","size"),old=("old","mean"),new=("new","mean"),
                                  adjusted=("adjusted","mean"),weight=("weight","mean"),risk=("risk","mean"))
        f.save(a.reset_index(),OUT/(col+".csv"))
        print(a.round(6).to_string())
    f.assess(keys,lambda origin,a,b:transfer.predict(origin,x.loc[a:b],True),OUT)
    tab = pd.read_csv(OUT/"summary.csv").set_index("model")
    controls = tab[tab.index.str.startswith("random")]
    print("Regime vs shuffles:",int((controls.pooled<tab.loc["regime","pooled"]).sum()),"of",len(controls))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
