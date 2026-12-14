"""One score per observed stock snapshot. No separate day or stock labels or fitted towers."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

import snapshot_features as sf
from market_models import BASE, normal_scores

SEED = 81141
MARKET = [*BASE, "breadth_decay", "breadth", "mean5", "persistence", "persistence_change",
          "body", "closing", "dispersion5", "sector_spread", "turn_imbalance", "network_gap"]
LOCAL = [*sf.NODE, "ind_lead", "ana_lead", "sh_lead", "consensus", "shared_shock",
         "n0", "n1", "s1", "s2", "s3", "s4"]
TAGS = ("markov", "conditional", "conditional_peer", "pair_linear", "pair_prior",
        "pair_no_graph", "joint_trees", "pair_mlp")


def observed_transitions(s, n):
    """Analogues for (current direction, previous direction, relative network signal).

    Each of the three source transitions has its own intercept removed, so
    a broad rally does not count as evidence for a stock-specific transition.
    Use only the lag flags in this one snapshot, no panel shifts.
    """
    def code(k, graph):
        z = 2 * (s[:, k] > 0).astype(int) + (s[:, k + 1] > 0)
        if graph:
            z = 3 * z + np.digitize(n[:, k] - n[:, k].mean(), [-.18, .18])
        return z

    valid = (s[:, :-1] != 0) & (s[:, 1:] != 0)
    result = []
    for graph, cells in [(False, 4), (True, 12)]:
        numerator, counts = np.zeros(cells), np.zeros(cells)
        for k in (1, 2, 3):
            good = valid[:, k] & (s[:, k - 1] != 0)
            if not good.any():
                continue
            keys = code(k, graph)[good]
            target = s[good, k - 1]
            numerator += np.bincount(keys, weights=target - target.mean(), minlength=cells)
            counts += np.bincount(keys, minlength=cells)
        delta = (numerator / (counts + 500.))[code(0, graph)]
        delta[~valid[:, 0]] = 0.
        result.append(delta)
    return np.column_stack(result)


def augment(rows):
    if "label" in rows or not rows.date_enc.is_monotonic_increasing:
        raise ValueError("Expected date-sorted rows with no target")
    out = []
    for _, part in rows.groupby("date_enc", sort=False):
        s = part[[f"s{k}" for k in range(5)]].to_numpy(float)
        n = part[[f"n{k}" for k in range(5)]].to_numpy(float)
        out.append(observed_transitions(s, n))
    local = rows[["date_enc", *LOCAL]].copy()
    local[["memory", "peer_memory"]] = np.vstack(out)
    return local


def sample_pairs(y, dates, seed, size=400000):
    """Independent uniforms over positive and negative rows match pooled AUC."""
    if len(y) != len(dates) or not np.isin(y, [0, 1]).all() or dates.max() > 249:
        raise ValueError("Expected binary training data only")
    rng = np.random.default_rng(seed)
    p, q = [rng.choice(np.flatnonzero(y == k), size=size) for k in (1, 0)]
    pos = np.bincount(dates[y == 1], minlength=dates.max() + 1)
    neg = np.bincount(dates[y == 0], minlength=dates.max() + 1)
    expected = 1. - float(pos @ neg) / (pos.sum() * neg.sum())
    observed = (dates[p] != dates[q]).mean()
    if abs(observed - expected) > 6 * np.sqrt(expected * (1 - expected) / size) + 1 / size:
        raise RuntimeError("Unexpected proportion of cross-day pairs")
    return p, q, dict(pairs=size, cross=int((dates[p] != dates[q]).sum()),
                      expected=expected, observed=observed)


def prior(local, context, peer):
    # Conditional log-odds prior. Strength and direction of a move depend on
    # that stock's recent history and its own network, including on new dates.
    level = context[:, :3].mean(axis=1)
    trend = np.tanh(np.maximum(context[:, -1], 0.) / .05)
    breadth = context[:, 3]
    sign = local.sign.to_numpy(float)
    memory = local.memory.to_numpy()
    if peer:
        memory = .5 * (memory + local.peer_memory.to_numpy())
    exposure = 1 + .12 * local.turn_rank.to_numpy() + .08 * local.ret_rank.to_numpy() * sign
    return .24 * exposure * (level + .25 * trend * breadth) + .25 * memory + .025 * trend * sign


def design(day, local, reference, peer=True):
    if any(k in day for k in ("rate", "stay", "bounce")) or "label" in local:
        raise ValueError("Inputs must not contain labels")
    ids = day.index.get_indexer(local.date_enc)
    if ids.min() < 0:
        raise ValueError("Missing snapshot")
    z = normal_scores(day, reference)
    # Rank-transform daily inputs on the training prefix. Use raw persistence
    # for conditional terms only, since zero has a specific meaning.
    persistence = day.persistence.to_numpy()
    context = np.column_stack([z, persistence])[ids]
    trend = np.tanh(np.maximum(context[:, -1], 0.) / .05)
    anchor = prior(local, context, peer)
    own = local[sf.NODE + ["s1", "s2", "s3", "s4"]].to_numpy(float)
    m = local.memory.to_numpy()
    stock = np.column_stack([own, 8 * m, own[:, :4] * trend[:, None]])
    if peer:
        graph = local[["ind_lead", "ana_lead", "sh_lead", "consensus", "shared_shock",
                       "n0", "n1", "peer_memory"]].to_numpy(float)
        graph[:, -1] *= 8.
        stock = np.column_stack([stock, graph])
    # Non-additive single predictor. Coefficients of the joint terms are
    # learned in the same loss as the marginal terms.
    cross = stock[:, :8] * context[:, :3].mean(axis=1, keepdims=True)
    x = np.column_stack([context[:, :-1], stock, cross])
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite design")
    return x, anchor


def pair_logit(x, offset, p, q, penalty):
    d = np.ascontiguousarray(x[p] - x[q])
    prior_diff = offset[p] - offset[q]

    def loss(w):
        score = d @ w + prior_diff
        value = np.logaddexp(0., -score).mean() + penalty @ (w ** 2) / 2
        grad = -(expit(-score) @ d) / len(d) + penalty * w
        return value, grad
    result = minimize(loss, np.zeros(d.shape[1]), jac=True, method="L-BFGS-B",
                      options={"maxiter": 100, "gtol": 1e-7})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def neural(x, future, p, q):
    import torch
    from torch import nn
    device = "cuda" if torch.cuda.is_available() else "cpu"
    a, b = [torch.as_tensor(z, device=device, dtype=torch.float32) for z in (x, future)]
    pairs = torch.as_tensor(np.stack([p, q], 1), device=device, dtype=torch.long)
    votes = []
    for seed in (903, 904, 905):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(x.shape[1], 48), nn.SiLU(), nn.Dropout(.25),
                              nn.Linear(48, 16), nn.SiLU(), nn.Linear(16, 1)).to(device)
        optim = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.06)
        for _ in range(3):
            for batch in pairs[torch.randperm(len(pairs), device=device)].split(8192):
                s = model(a[batch]).squeeze(-1)
                loss = nn.functional.softplus(s[:, 1] - s[:, 0]).mean()
                optim.zero_grad(set_to_none=True)
                loss.backward()
                optim.step()
        model.eval()
        with torch.no_grad():
            votes.append(model(b).flatten().cpu().numpy().astype(float))
    return np.mean(votes, axis=0)


def run(train_day, train, y, next_day, future, tags=TAGS):
    from lightgbm import LGBMClassifier
    cutoff = int(train.date_enc.max())
    if cutoff >= 250 or train_day.index.max() != cutoff or future.date_enc.min() <= cutoff + 1:
        raise ValueError("Check training cutoff and one-day embargo")
    if not set(tags).issubset(TAGS):
        raise ValueError("Unknown model")
    ref = {c: np.sort(train_day[c].to_numpy()) for c in MARKET}
    dates = train.date_enc.to_numpy(dtype=np.int64)
    p, q, audit = sample_pairs(y, dates, SEED + cutoff)
    result = {}
    if "markov" in tags:
        result["markov"] = future.memory.to_numpy()
    for peer in (False, True):
        raw = "conditional_peer" if peer else "conditional"
        fitted = "pair_prior" if peer else "pair_no_graph"
        keys = {raw, fitted}
        if peer:
            keys.update(("pair_linear", "pair_mlp", "joint_trees"))
        if not keys.intersection(tags):
            continue
        b, h = design(next_day, future, ref, peer)
        if raw in tags:
            result[raw] = h
        if not (keys - {raw}).intersection(tags):
            continue
        a, offset = design(train_day, train, ref, peer)
        if fitted in tags:
            # Stronger shrinkage for context because a day is repeated ~3,200 times.
            reg = np.full(a.shape[1], .65)
            reg[:len(MARKET)] = 6.
            result[fitted] = h + b @ pair_logit(a, offset, p, q, reg)
        if not peer:
            continue
        if "pair_linear" in tags:
            result["pair_linear"] = b @ pair_logit(a, np.zeros_like(offset), p, q, .5 * np.ones(a.shape[1]))
        if "joint_trees" in tags:
            model = LGBMClassifier(n_estimators=45, num_leaves=7, max_depth=3,
                                   learning_rate=.04, min_child_samples=12000,
                                   colsample_bytree=.65, random_state=SEED,
                                   deterministic=True, force_col_wise=True, n_jobs=4, verbosity=-1)
            model.fit(a, y)
            result["joint_trees"] = model.booster_.predict(b, raw_score=True, num_threads=4)
        if "pair_mlp" in tags:
            result["pair_mlp"] = neural(a, b, p, q)
    return result, audit
