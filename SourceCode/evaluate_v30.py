"""Train-only chronological review for the V30 concentration experiment."""
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import concentration_v30 as c
import dispersion_v12 as dm
import evaluate_v12 as v12
import market_evaluation as ev
from review_v24 import TRAIN, PRIMARY, SHIFTS, categories, peak_mib, sha

OUT, CACHE = Path("Results/V30"), Path("outputs/v30")
RECORD = Path("experiments/concentration_v30.json")
CANDIDATES = {"V21_C": "BASC", "V21_S": "BAS"}
FIELDS = ["pooled", "daily", "cross", "sparse12", "far", "short",
          "far_close", "far_middle", "far_large", "short_close", "short_middle", "short_large"]


def read_prefix(archive, key, count, allow_tail=False):
    """Read only a known chronological prefix, including from mixed caches."""
    with archive.open(key+".npy") as f:
        if np.lib.format.read_magic(f) != (1,0):
            raise ValueError("Unsupported historic archive format")
        shape, order, dtype = np.lib.format.read_array_header_1_0(f)
        if (len(shape)!=1 or order or dtype.kind not in "ifu" or shape[0]<count
                or (not allow_tail and shape!=(count,))):
            raise ValueError("Unexpected score layout")
        return np.frombuffer(f.read(count*dtype.itemsize), dtype=dtype, count=count)


def aligned(period, origin, first, last, keys):
    if TRAIN.get(period)!=(origin, first, last) or last>249 or keys.date_enc.max()>249:
        raise ValueError("Expected a prespecified Train window")
    rows = keys.loc[keys.date_enc.between(first,last)]
    stem = "offset_" if period.startswith("offset_") else "baseline_"
    previous = pd.read_parquet(Path("outputs/v10")/f"{stem}{origin}.parquet",
                               columns=["sample_id","date_enc"],use_threads=False,
                               filters=[("date_enc",">=",first),("date_enc","<=",last)])
    for k in previous:
        np.testing.assert_array_equal(previous[k], rows[k])
    with ZipFile(Path("outputs/v21")/(period+".npz")) as f:
        date, y, base = [read_prefix(f,k,len(rows),period=="offset_225") for k in ("date","label","V21")]
    np.testing.assert_array_equal(rows.date_enc,date)
    np.testing.assert_array_equal(rows.label,y)
    return date, y.astype(float), base.astype(float)


def market_wins(level, pairs):
    delta = np.subtract.outer(np.asarray(level), np.asarray(level))
    if not np.isfinite(delta).all():
        raise ValueError("Invalid market scores")
    return pairs*((delta>0) + .5*(delta==0))


class Block:
    def __init__(self, date, y, base):
        self.date, self.y, self.base = date, y, base
        self.days, self.n = np.unique(date, return_counts=True)
        self.idx = date-self.days[0]
        self.bounds = np.r_[0, self.n.cumsum()]
        self.pos = np.bincount(self.idx,weights=y)
        self.rate = self.pos/self.n
        self.pairs = np.outer(self.pos,self.n-self.pos)
        self.masks = categories(self.days, self.rate)
        self.loo = np.ones_like(self.pairs)-np.eye(len(self.days))
        self.loo_den = ev.quadratic(self.loo,self.pairs)
        self.four = v12.sparse_four() if len(self.days)==50 else None
        if self.four is not None:
            self.four_den = ev.quadratic(self.four,self.pairs)
        self.phase = np.eye(12)[(self.days-self.days[0])%12].T
        self.phase_den = ev.quadratic(self.phase,self.pairs)
        self.wins, self.stats = {}, {}
        self.reference, ref, pairs, self.level, self.daily = ev.block_metrics(y,date,base)
        np.testing.assert_array_equal(self.pairs,pairs)
        self.wins["V21"] = ref
        self.stats["V21"] = self.measure(ref)
        for field in ["pooled","daily","sparse12","cross"]:
            np.testing.assert_allclose(self.stats["V21"][field],self.reference[field],rtol=0,atol=1e-12)

    def measure(self, wins):
        total = self.pairs.sum()
        out = dict(pooled=wins.sum()/total, daily=np.mean(wins.diagonal()/self.pairs.diagonal()),
                   cross=(wins.sum()-wins.trace())/(total-self.pairs.trace()),
                   sparse12=np.mean(ev.quadratic(self.phase,wins)/self.phase_den))
        for key, mask in self.masks.items():
            out[key] = wins[mask].sum()/self.pairs[mask].sum() if mask.any() else np.nan
        return out

    def adjusted(self, delta, check=True):
        if not np.isfinite(delta).all() or np.max(abs(delta))>c.CAP+1e-12:
            raise ValueError("Out-of-bounds adjustment")
        score = self.base+delta[self.idx]
        if check:
            _, wins, pairs, level, daily = ev.block_metrics(self.y, self.date, score)
            np.testing.assert_array_equal(self.daily,daily)
            np.testing.assert_array_equal(pairs,self.pairs)
            np.testing.assert_allclose(level-self.level,delta,rtol=0,atol=1e-10)
        else:
            wins = ev.compare_matrix(self.y,score,self.bounds)
        np.testing.assert_array_equal(wins.diagonal(),self.wins["V21"].diagonal())
        return wins

    def compare(self, name, ref, wins, level=None):
        self.wins[name] = wins
        values = self.measure(wins)
        self.stats[name] = values
        delta = wins-self.wins[ref]
        loo = ev.quadratic(self.loo,delta)/self.loo_den
        out = dict(model=name,reference=ref,**values,min_loo=loo.min(),max_loo=loo.max())
        for key in FIELDS:
            out["gain_"+key] = values[key]-self.stats[ref][key]
        if self.four is not None:
            four = ev.quadratic(self.four,delta)/self.four_den
            out.update(gain_four=four.mean(),positive_four=np.mean(four>1e-12))
        if level is not None:
            out.update(shift_sd=level.std(),shift_max=np.max(abs(level)),
                       capped=np.mean(abs(level)>=c.CAP-1e-12))
        return out

    def review(self, pred):
        np.testing.assert_array_equal(pred.index,self.days)
        self.pred = pred
        records = []
        for name, ref, level in [
                ("raw","raw",pred.raw),("B","raw",pred.B),("BA","B",pred.BA),
                ("BAS","BA",pred.BAS),("BASC","BAS",pred.BASC),
                ("reverse_S","BA",pred.BA-pred.dS),("reverse_C","BAS",pred.BAS-pred.dC)]:
            wins = market_wins(level,self.pairs)
            records.append(self.compare(name,ref,wins))
        records.append(self.compare("V21","V21",self.wins["V21"]))
        for name, change in [("V21_S",pred.dS),("V21_C",pred.dC),("V21_SC",pred.dS+pred.dC),
                             ("V21_reverse_S",-pred.dS),("V21_reverse_C",-pred.dC)]:
            delta = c.shift(change)
            records.append(self.compare(name,"V21",self.adjusted(delta),delta))
        return records

    def placebo(self, change, stage):
        ref = "BA" if stage=="S" else "BAS"
        anchor = self.pred[ref].to_numpy()
        shifted = market_wins(anchor+change,self.pairs)
        perturbed = self.adjusted(c.shift(change),check=False)
        data = []
        for model, base, wins in [(ref+stage,ref,shifted),("V21_"+stage,"V21",perturbed)]:
            fields = self.measure(wins)
            gains = {"gain_"+k:fields[k]-self.stats[base][k] for k in ("pooled","sparse12","far")}
            data.append(dict(model=model,reference=base,**gains))
        return data


def fit(origin, first, last, x, y):
    model = c.fit_prefix(origin,x.loc[:origin-2],y.loc[:origin-2])
    pred = model.predict(x.loc[first:last])
    return model,pred


def parameters(model):
    o = model.origin
    rows = [dict(origin=o,fit_end=o-2,stage="ridge",intercept=model.intercept,
                 **dict(zip(c.INPUT,model.coefficients,strict=True)))]
    for label, values in [("center",model.center),("scale",model.scale)]:
        rows.append(dict(origin=o,fit_end=o-2,stage=label,**dict(zip(c.BASE,values,strict=True))))
    for k,(name,(coeff,scale)) in enumerate(zip(c.STAGES,model.projections,strict=True)):
        rows.append(dict(origin=o,fit_end=o-2,stage=name,intercept=coeff[0],residual_sd=scale,
                         **dict(zip(c.INPUT[:len(c.BASE)+k],coeff[1:],strict=True))))
    return rows


def small_groups(period, x, pred, y, model):
    rows = []
    for stage in ("S","C"):
        z = pred["z"+stage]
        matches = c.matched_dates(x.loc[pred.index],z,stage)
        direction = np.sign(model.coefficients[c.INPUT.index(stage)])
        for pair in matches:
            high, low = pair["high"],pair["low"]
            diff = float(y.loc[high]-y.loc[low])
            ordered = direction*diff
            rows.append(dict(period=period,**pair,high_z=z.loc[high],low_z=z.loc[low],
                             far=abs(high-low)>=12,high_rate=y.loc[high],low_rate=y.loc[low],
                             difference=diff,sign=direction,signed_gap=ordered,
                             hit=.5 if ordered==0 else float(ordered>0)))
    return rows


def negative_controls(period, block, inputs, y, nulls):
    origin, first, last = TRAIN[period]
    rows = []
    for idx, stage in enumerate(("S","C")):
        source = inputs.copy()
        for j in range(c.REPS):
            # Only the column under consideration is shuffled. Holding S fixed in
            # the C placebo is equivalent to restoring the actual side means.
            source[stage] = nulls[:,j,idx]
            _, pred = fit(origin,first,last,source,y)
            for row in block.placebo(pred["d"+stage].to_numpy(),stage):
                rows.append(dict(period=period,draw=j,stage=stage,**row))
    return rows


def aggregate(folds, nulls):
    reference = (nulls.groupby(["model","draw"])[["gain_pooled","gain_sparse12","gain_far"]]
                      .mean().reset_index())
    records = []
    for name, g in folds.groupby("model",sort=False):
        group = g.set_index("period")
        main = group.loc[PRIMARY]
        cols = [*FIELDS, "gain_four", "positive_four", *["gain_"+k for k in FIELDS]]
        r = dict(model=name,reference=group.reference.iloc[0],**main[cols].mean().to_dict(),
                 wins=int((main.gain_pooled>1e-12).sum()),
                 sparse_wins=int((main.gain_sparse12>1e-12).sum()),
                 far_wins=int((main.gain_far>1e-12).sum()),
                 min_loo=(main.gain_pooled.sum()+(main.min_loo-main.gain_pooled).min())/3,
                 max_loo=(main.gain_pooled.sum()+(main.max_loo-main.gain_pooled).max())/3)
        for k in ("pooled","sparse12","far"):
            r["frozen_"+k] = group.loc["frozen","gain_"+k]
            r["shift_"+k] = group.loc[SHIFTS,"gain_"+k].mean()
        null = reference.loc[reference.model==name]
        if len(null):
            assert len(null)==c.REPS
            for k in ("pooled","sparse12","far"):
                r["null_"+k] = null["gain_"+k].median()
                r["beat_"+k] = int((r["gain_"+k]>null["gain_"+k]).sum())
        records.append(r)
    summary = pd.DataFrame(records).set_index("model")
    summary["candidate"] = summary.index.isin(CANDIDATES)
    summary["train_pass"] = False
    summary["failed_checks"] = ""
    for name, stage in CANDIDATES.items():
        row = summary.loc[name]
        keys = ["gain_pooled","gain_sparse12","gain_four","gain_far","frozen_sparse12",
                "shift_pooled","shift_far"]
        failed = [k for k in keys if row[k]<=1e-12 or not np.isfinite(row[k])]
        failed += [k for k in ("wins","sparse_wins") if row[k]<2]
        if row.gain_pooled<=row.null_pooled:
            failed.append("null_median")
        if summary.loc[stage,"gain_pooled"]<=1e-12:
            failed.append("standalone")
        summary.at[name,"failed_checks"] = ",".join(failed)
        summary.at[name,"train_pass"] = not failed
    return summary.reset_index(),reference


def train():
    OUT.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    stamp = {str(p):sha(p) for p in [OUT/"protocol.md",Path("SourceCode/concentration_v30.py"),
                                     Path("SourceCode/evaluate_v30.py")]}
    data, nulls, rate, keys = c.history()
    inputs = data[c.INPUT]
    np.savez_compressed(CACHE/"train_placebo.npz", values=nulls, dates=inputs.index.to_numpy())
    locked = pd.read_csv("outputs/v24/train_folds.csv")
    rows, daily, matches, weights, fake, origins = [], [], [], [], [], set()
    for name, (origin, first, last) in TRAIN.items():
        model, pred = fit(origin,first,last,inputs,rate)
        if origin not in origins:
            weights.extend(parameters(model))
            origins.add(origin)
        block = Block(*aligned(name,origin,first,last,keys))
        np.testing.assert_allclose(rate.loc[first:last],block.rate,atol=1e-12,rtol=0)
        prior = locked[(locked.period==name)&(locked.model=="V21")].iloc[0]
        for k in ("pooled","daily","sparse12","far"):
            np.testing.assert_allclose(block.stats["V21"][k],prior[k],atol=1e-9,rtol=0)
        for record in block.review(pred):
            rows.append(dict(period=name,origin=origin,fit_end=origin-2,first=first,last=last,
                             days=len(pred),n_rows=len(block.y),**record))
        daily.append(pred.assign(period=name,rate=block.rate,V21=block.level,
                                 shift_S=c.shift(pred.dS),shift_C=c.shift(pred.dC),
                                 shift_SC=c.shift(pred.dS+pred.dC)).reset_index())
        if name in PRIMARY:
            matches.extend(small_groups(name,inputs,pred,rate,model))
            fake.extend(negative_controls(name,block,inputs,rate,nulls))
        print("verified",name,"peak",peak_mib(),"MiB",flush=True)
    folds, placebo = pd.DataFrame(rows), pd.DataFrame(fake)
    summary, reference = aggregate(folds,placebo)
    tables = dict(features=data.reset_index(),folds=folds,daily=pd.concat(daily,ignore_index=True),
                  matches=pd.DataFrame(matches),weights=pd.DataFrame(weights),
                  placebo=placebo,placebo_means=reference,summary=summary)
    digests = {}
    for key, frame in tables.items():
        path = key+".csv"
        dm.save_csv(frame,path,OUT)
        digests[path] = sha(OUT/path)
    passing = summary.loc[summary.train_pass,"model"].tolist()
    record = dict(protocol="Results/V30/protocol.md",seed=c.SEED,repeats=c.REPS,
                  cap=c.CAP,reference="V21",train_windows=TRAIN,validation=False,
                  train_pass=passing,inputs=c.INPUT,ridge="alpha = number of days",
                  code_sha256=stamp,table_sha256=digests,peak_mib=peak_mib(),
                  null_sha256=sha(CACHE/"train_placebo.npz"),
                  summary=json.loads(summary.to_json(orient="records",double_precision=12)))
    dm.save_json(RECORD,record)
    print(summary[["model","gain_pooled","gain_sparse12","gain_far","gain_four",
                   "frozen_sparse12","shift_pooled","shift_far","beat_pooled","train_pass"]]
          .round(6).to_string(index=False))
    print("Passed Train:",passing,flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        train()
