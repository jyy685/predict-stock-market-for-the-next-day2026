"""Exploratory controls after seeing the first replay. Does not modify its decision."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_matching as sm
import score_panels as sp
import score_replay as sr
import score_ledger as ledger

B = sm.B
CANDIDATES = sp.TEN + sp.NEW


def sparse_prior(origin):
    """Original 12 phases, averaged separately; exclude the immediate predecessor."""
    folds = []
    for k in sp.ev.ORIGINS:
        if k >= origin:
            break
        d, _, w, p = sp.read(k, k, min(k+49, origin-2))
        assert d.max()+1 < origin and d.max() <= 249
        phase = ((d[:, None]-k) % 12 == np.arange(12)).T.astype(float)
        denom = sp.ev.quadratic(phase, p)
        folds.append([np.mean(sp.ev.quadratic(phase, v)/denom) for v in w])
    return np.array(folds)


def effects(folds, ref):
    mean, floor = folds.mean(0), folds.min(0)
    x, y = mean-mean[ref], floor-floor[ref]
    return dict(tie=x*0., sparse_delta=x, half=.5*x, minimum_delta=y,
                same_sign=np.where(x*y>0., x, 0.))


def phase_forward():
    rows = []
    for protocol in ("count", "gap", "frozen"):
        for start, stop in (sr.WINDOWS if protocol != "frozen" else [(150, 249)]):
            d, _, wins, pairs = sp.read(start if protocol != "frozen" else 100, start, stop)
            if protocol == "count":
                n, gap = 18, 2 if len(d) == 50 else 1
            else:
                n, gap = {25:2, 50:4, 100:8}[len(d)], 12
            idx = sm.calendars(len(d), n, gap, 128, sm.SEED+start+1000*n)
            forecast = effects(sparse_prior(start), B)
            scores = sm.paired(wins, pairs, idx)
            actual = scores - scores[:, [B]]
            for method, diff in forecast.items():
                for j, name in enumerate(sp.NAMES):
                    if j == B:
                        continue
                    error = abs(actual[:,j] - diff[j])
                    rows.append(dict(protocol=protocol, start=start, model=name,
                                     group="prior" if name in sp.OLD else "new",
                                     method=method, mae=error.mean(), predicted=diff[j],
                                     mean_gain=actual[:,j].mean(), call=abs(diff[j])>1e-12,
                                     direction=(actual[:,j]*diff[j]>0.).mean()))
    table = pd.DataFrame(rows)
    sr.write(table, "phase_windows")
    metrics = table.groupby(["group","protocol","method"])[["mae","call","direction"]].mean()
    sr.write(metrics.reset_index(), "phase_summary")
    print("Supplementary checks", metrics.mae.unstack("method").round(6).to_string(), sep="\n")


def repeat(seeds):
    """Measure sensitivity to calendar sampling; all seeds reuse the same time spans."""
    base = sm.SEED
    rows = []
    observed = sm.states()
    try:
        for seed in range(base, base+seeds):
            sm.SEED = seed
            sm.history.cache_clear()
            for tag in ("count","gap"):
                inner = sr.train_lessons(observed, tag)
                for i, (a,b) in enumerate(sr.WINDOWS):
                    df = pd.DataFrame(sm.forward(a,b,tag,observed,inner[:i])[1])
                    df = df.loc[df.group=="prior"].groupby("method").mae.mean()
                    rows.append(dict(seed=seed, protocol=tag, start=a, tie=df.tie, shrink=df.shrink,
                                     change=df.shrink-df.tie))
    finally:
        sm.SEED = base
        sm.history.cache_clear()
    checks = pd.DataFrame(rows)
    sr.write(checks, "seeds")
    by = checks.groupby(["seed","protocol"])[["tie","shrink","change"]].mean()
    print(by.change.unstack().round(6).to_string())
    return by.change.unstack()


def bootstrap():
    """Resample 5-day moving blocks inside each Train fold, retaining original sparse phases."""
    rng = np.random.default_rng(sm.SEED)
    sample = []
    for k in sp.ev.ORIGINS:
        d, names, w, p = sp.read(k,k,k+49)
        # Assign one multiplicity to each contiguous 5-day block. Apply these
        # multiplicities to the actual phase identities, never concatenate time.
        starts = rng.integers(0, 50, (2000,10))
        indices = ((starts[:,:,None] + np.arange(5)) % 50).reshape(2000,50)
        weights = np.zeros((2000,50))
        np.add.at(weights, (np.arange(2000)[:,None],indices), 1.)
        total = np.zeros((2000, len(names)))
        valid = np.zeros(len(weights))
        for phase in range(12):
            idx = np.arange(phase,len(d),12)
            draw = weights[:, idx]
            denom = sp.ev.quadratic(draw, p[np.ix_(idx,idx)])
            keep = (draw>0).sum(1) >= 2
            valid += keep
            for j, mat in enumerate(w-w[B]):
                value = sp.ev.quadratic(draw, mat[np.ix_(idx,idx)])
                total[keep,j] += value[keep]/denom[keep]
        if np.min(valid) < 1:
            raise ValueError("Empty bootstrap")
        sample.append(total/valid[:,None])
    return np.quantile(np.mean(sample,axis=0), [.1,.9], axis=0)


def shadow():
    folds = sparse_prior(275)
    raw = effects(folds, B)
    ledger = pd.read_csv(sp.OUT/"pre_submission_20261214.csv").set_index("version")
    local = sp.summary()
    np.testing.assert_allclose(folds.mean(0), local["sparse"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(folds.min(0), local.worst_sparse, atol=1e-12, rtol=0)
    block = bootstrap()
    rows = []
    for model in CANDIDATES:
        j = sp.NAMES.index(model)
        diffs = folds[:,j]-folds[:,B]
        rows.append(dict(version=model, sha256=ledger.at[model,"sha256"], reference=sp.REF,
                         known=sr.REFERENCE_SCORE, phase_forecast=sr.REFERENCE_SCORE+raw["sparse_delta"][j],
                         half_forecast=sr.REFERENCE_SCORE+raw["half"][j],
                         phase_gain=diffs.mean(), min_gain=diffs.min(), max_gain=diffs.max(),
                         block_lo=block[0,j], block_hi=block[1,j], wins=(diffs>0).sum(),
                         validation_gain=local.at[model,"val_pooled"]-local.at[sp.REF,"val_pooled"]))
    table = pd.DataFrame(rows)
    path = sp.OUT/"shadow_20261214.csv"
    encoded = table.to_csv(index=False, float_format="%.9f", lineterminator="\n").encode()
    if path.exists() and path.read_bytes()!=encoded:
        raise ValueError("Frozen secondary forecast changed")
    if not path.exists():
        path.write_bytes(encoded)
    print(table.drop(columns="sha256").round(6).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        phase_forward()
        shadow()
        changes = repeat(10)
        sp.v5.save_json(ledger.SECONDARY, dict(shadow_sha256=sr.export.sha256(ledger.SHADOW),
                        exploratory=True, bootstrap_draws=2000, block_days=5,
                        seeds=len(changes), lower_mae=(changes < 0).sum().to_dict(),
                        mean_mae_change=changes.mean().to_dict()))
        sr.write(ledger.compare(ledger.verify()), "rank_movement")
