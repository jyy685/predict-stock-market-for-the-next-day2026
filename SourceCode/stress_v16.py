"""Follow-up checks defined in Results/V16/stress_protocol.md. No model selection."""
import json
import hashlib

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

import dispersion_v12 as dm
import market_evaluation as ev
import review_v16 as rv
import sensitivity_v16 as s

CHECK = ["mix_full", "mix_half", "mix_beta"]
REPS = 100


def scenarios(panel, y, period, origin, lo, hi, offset=False):
    m = rv.get_fit(panel, y, origin)
    obs = panel.cut(lo, hi)
    comp = m.components(obs)
    truth = y[obs.keys.index]
    v = rv.reference(obs, truth, origin, offset)
    scores = s.corrected(v, obs.idx, comp)
    return m, obs, comp, truth, {rv.BASE: v, **{k: scores[k] for k in CHECK}}


def matched_mappings(panel, model, rng):
    """Exchange complete stock profiles inside historical size-by-turnover strata."""
    train = panel.cut(0, model.origin-2)
    ids = model.names.get_indexer(train.stk)
    bins = []
    for name in ["size", "turn"]:
        obs = train.x[:, s.FEATURES.index(name)]
        mean = np.bincount(ids, weights=obs) / np.bincount(ids)
        bins.append(np.floor((rankdata(mean) - 0.5) * 5 / len(mean)))
    stratum = (bins[0] + bins[1]*5).astype(int)
    maps = np.tile(np.arange(len(model.names)), (REPS+1, 1))
    for key in np.unique(stratum):
        cols = np.flatnonzero(stratum == key)
        maps[1:, cols] = cols[rng.random((REPS, len(cols))).argsort(axis=1)]
    np.testing.assert_array_equal(stratum[maps], np.broadcast_to(stratum, maps.shape))
    return maps


def null_distributions(panel, model, obs, comp, truth, base):
    rng = np.random.default_rng(s.SEED+model.origin)
    mu, r, sigma = s.center(base, obs.idx)
    z = r/sigma[obs.idx]
    d = s.direction(mu)
    # Row zero always contains the unperturbed score.
    mapped = matched_mappings(panel, model, rng)
    valid = comp["known"]
    ix = np.where(valid, model.names.get_indexer(obs.stk), len(model.names))
    random_stock = np.pad(model.effects[mapped], ((0, 0), (0, 1), (0, 0)))
    seq = np.r_[np.arange(len(d))[None, :], rng.random((REPS, len(d))).argsort(axis=1)]
    predictions = {(k, t): np.zeros(REPS+1) for k in CHECK for t in ["id", "calendar"]}

    def normalize(x):
        return (x-x.mean(1, keepdims=True))/np.maximum(x.std(1, keepdims=True), 1e-10)

    def daily_auc(pred, target):
        p = target.sum()
        return (rankdata(pred, axis=1) @ target - p*(p+1)*0.5)/(p*(len(target)-p))

    for j, (a, b) in enumerate(zip(obs.boundaries, obs.boundaries[1:])):
        common = comp["common"][a:b]
        full = common + comp["fitted"][a:b]
        permuted = random_stock[:, ix[a:b], :]
        all_ids = permuted + common[None, :, :]
        signal = d[seq[:, j], None]
        amp = comp["amp"][j]
        x = all_ids[:, :, 0] + all_ids[:, :, 1]*d[j] + all_ids[:, :, 2]*amp
        w = full[:, 0] + full[:, 1]*signal + full[:, 2]*amp
        u = permuted[:, :, 1] * d[j]
        h = comp["fitted"][a:b, 1] * signal
        for kind, val, beta in [("id", x, u), ("calendar", w, h)]:
            normalized = normalize(val)
            for key, weight, v in [("mix_full", 0.25, normalized), ("mix_half", 0.5, normalized),
                                   ("mix_beta", 0.25, normalize(beta))]:
                adjusted = (1-weight)*z[a:b] + weight*v
                predictions[(key, kind)] += daily_auc(adjusted, truth[a:b]) / len(d)
    return predictions


def ablate(panel, y, model, obs, comp, base):
    mu, r, sigma = s.center(base, obs.idx)
    z = r/sigma[obs.idx]
    d = s.direction(mu)[obs.idx]
    amp = comp["amp"][obs.idx]
    common, fixed_id = comp["common"], comp["fitted"]
    all_terms = common + fixed_id

    def half(score):
        return mu[obs.idx] + sigma[obs.idx]*s.unit(z+s.unit(score, obs.idx), obs.idx)

    def total(x, scale=1.0):
        return half(x[:, 0] + x[:, 1]*d*scale + x[:, 2]*amp)

    results = {
        "half_no_id": total(common),
        "half_no_id_slope": total(all_terms - fixed_id * np.array([0, 1, 1])),
        "half_no_id_intercept": total(all_terms - fixed_id * np.array([1, 0, 0])),
        "half_neutral": total(all_terms, 0.0),
        "half_reverse": total(all_terms, -1.0),
        "half_weak_signal": total(all_terms, 0.5),
        "half_strong_signal": total(all_terms, 2.0),
    }
    for tag, factor in [("half_less_shrink", 0.5), ("half_more_shrink", 2.0)]:
        m = rv.get_fit(panel, y, model.origin, s.STOCK_L2 * factor)
        results[tag] = total(common + m.components(obs)["fitted"])
    return results


def schedules(panel, y):
    _, obs, _, truth, preds = scenarios(panel, y, "early", 50, 50, 249)
    rng = np.random.default_rng(s.SEED)
    dates = np.stack([np.sort(rng.choice(200-11*15, size=16, replace=False)) for _ in range(5000)])
    dates += 11 * np.arange(16)
    assert dates.min() >= 0 and dates.max() <= 199 and np.min(np.diff(dates)) >= 12
    masks = np.zeros((len(dates), 200))
    masks[np.arange(len(dates))[:, None], dates] = 1
    output = []
    for key, score in preds.items():
        _, wins, den, _, _ = ev.block_metrics(truth, obs.keys.date_enc.to_numpy(), score)
        auc = ev.quadratic(masks, wins)/ev.quadratic(masks, den)
        if key == rv.BASE:
            first = auc
        diff = auc - first
        output.append(dict(model=key, samples=len(auc), avg=auc.mean(), delta=diff.mean(),
                           q05=np.quantile(diff, 0.05), q95=np.quantile(diff, 0.95),
                           positive=(diff>1e-12).mean(), median=np.median(diff)))
    return pd.DataFrame(output)


def groups(days):
    diagnostics = []
    worst = []
    for key in ["rolling", "validation", "frozen"]:
        periods = rv.PRIMARY if key == "rolling" else [key]
        t = days[days.period.isin(periods) & days.model.isin(CHECK)].copy()
        t["hit"] = (t.v12_level > 0) == (t.rate > 0.5)
        t["extreme"] = abs(t.rate-0.5) >= 0.2
        t["sign"] = np.where(t.rate > 0.5, "up", "down")
        for name, sub in t.groupby("model"):
            worst.append(sub.nsmallest(3, "delta_daily").assign(scope=key))
            masks = dict(all=np.ones(len(sub), bool), hit=sub.hit, miss=~sub.hit, extreme=sub.extreme,
                         extreme_hit=sub.extreme & sub.hit, extreme_miss=sub.extreme & (~sub.hit),
                         up=sub.sign=="up", down=sub.sign=="down", rally=sub.rate>=0.8, drop=sub.rate<=0.2)
            for group, mask in masks.items():
                part = sub.loc[mask]
                if not len(part):
                    continue
                diagnostics.append(dict(scope=key, model=name, group=group, n=len(part),
                                        daily=part.daily.mean(), delta_daily=part.delta_daily.mean(),
                                        worst_daily=part.daily.min(), worst_delta=part.delta_daily.min(),
                                        improved=(part.delta_daily>1e-12).mean()))
    return pd.DataFrame(diagnostics), pd.concat(worst, ignore_index=True)


def pair_conditions(period, obs, truth, scores):
    """Attribute pooled-AUC changes to pairs of days, solely after all scores exist."""
    dates = obs.keys.date_enc.to_numpy()
    out = []
    for key, score in scores.items():
        info, wins, pairs, level, _ = ev.block_metrics(truth, dates, score)
        if key == rv.BASE:
            rate = np.bincount(obs.idx, weights=truth)/obs.day.n.to_numpy()
            correct = ((level > 0) == (rate > 0.5)).astype(int)
            both = np.add.outer(correct, correct)
            masks = {"both_hit": both == 2, "one_hit": both == 1, "both_miss": both == 0}
            benchmark, old = wins, info["pooled"]
            continue
        gain = wins-benchmark
        values = {name: gain[mask].sum()/pairs.sum() for name, mask in masks.items()}
        np.testing.assert_allclose(sum(values.values()), info["pooled"]-old, rtol=0, atol=1e-12)
        out.append(dict(period=period, model=key, delta_pooled=info["pooled"]-old,
                        hits=int(correct.sum()), predicted_up=int((level > 0).sum()),
                        actual_up=int((rate > 0.5).sum()), **values))
    return out


def run():
    panel, y = s.read_panels(True)
    historic = pd.read_csv(rv.OUT/"folds.csv")
    days = pd.read_csv(rv.OUT/"daily.csv")
    by_state, worst = groups(days)
    rv.save_frame(by_state, "conditions.csv")
    rv.save_frame(worst, "worst_days.csv")
    offsets, ablations = [], []
    for k in [75, 125, 175, 225]:
        hi = min(k+49, 249)
        name = f"shift_{k}"
        _, obs, _, truth, scores = scenarios(panel, y, name, k, k, hi, True)
        offsets.extend(rv.measure(name, obs, truth, scores)[0])
        print(name, "evaluated", flush=True)
    rv.save_frame(pd.DataFrame(offsets), "offsets.csv")
    sample = schedules(panel, y)
    rv.save_frame(sample, "sparse16.csv")
    print(sample.to_string(index=False), flush=True)
    null, pairs = {}, []
    for period, (k, a, b) in rv.ORIGINS.items():
        m, obs, comp, target, scores = scenarios(panel, y, period, k, a, b)
        pairs.extend(pair_conditions(period, obs, target, scores))
        reference = scores[rv.BASE]
        perf = {rv.BASE: reference, **ablate(panel, y, m, obs, comp, reference)}
        rows, _, _ = rv.measure(period, obs, target, perf)
        ablations.extend(rows)
        print(period, "ablation measured", flush=True)
        if period == "frozen":
            continue
        draws = null_distributions(panel, m, obs, comp, target, reference)
        for (key, variation), values in draws.items():
            r = historic[(historic.period==period) & (historic.model==key)].iloc[0]
            np.testing.assert_allclose(values[0], r.daily, rtol=0, atol=1e-9)
        null[period] = draws
        print(period, "placebos measured", flush=True)
    rv.save_frame(pd.DataFrame(ablations), "ablation.csv")
    rv.save_frame(pd.DataFrame(pairs), "pairs.csv")
    null["rolling"] = {key: np.mean([null[p][key] for p in rv.PRIMARY], axis=0)
                       for key in null["100"]}
    out = []
    for period, draws in null.items():
        for (key, variant), vals in draws.items():
            obs, alt = vals[0], vals[1:]
            out.append(dict(period=period, model=key, placebo=variant, observed=obs,
                            perm_mean=alt.mean(), delta=obs-alt.mean(),
                            q025=np.quantile(alt, 0.025), q975=np.quantile(alt, 0.975),
                            wins=int((alt<obs-1e-12).sum()), draws=REPS))
    placebo = pd.DataFrame(out)
    rv.save_frame(placebo, "placebos.csv")
    record = json.loads(rv.RECORD.read_text(encoding="utf-8"))
    record["stress"] = dict(protocol_sha256=hashlib.sha256(
        (rv.OUT/"stress_protocol.md").read_bytes()).hexdigest(), comparisons=CHECK,
        permutations=REPS, offsets=[75, 125, 175, 225], last_offset_end=249,
        sparse16=json.loads(sample.to_json(orient="records", double_precision=12)))
    dm.save_json(rv.RECORD, record)
    print(placebo[placebo.period.isin(["rolling", "validation"])].to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
