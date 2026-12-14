"""Joint pairwise score with state-dependent shrinkage and observable price anchors."""
import numpy as np
import pandas as pd

import joint_rank as jr
import snapshot_features as sf
from market_models import BASE, FULL, normal_scores

EXTRA = ["zero_distance", "flat_fraction", "high_tail", "low_tail",
         "up_participation", "down_participation", "overnight_gap", "late_flow"]
TAGS = ("adaptive", "adaptive_price", "adaptive_no_peer", "adaptive_no_memory",
        "adaptive_plain", "adaptive_width", "adaptive_no_price_base")
MIXED = ("mixed", "mixed_no_price", "mixed_no_peer", "mixed_no_memory",
         "mixed_pooled", "mixed_no_transfer", "mixed_soft")


def price_features(frame):
    """Infer the zero-return boundary with the fewest same-day flag errors.

    Ties cannot be split. Units remain in the supplied cross-sectional z scores.
    """
    r, o, h, l, turn, flag = frame[["feature013", "feature001", "feature002",
                                  "feature003", "feature011", "up_lag0"]].to_numpy(float).T
    good = (r != 0) & (flag >= 0)
    r, flag, o, h, l, turn = [a[good] for a in (r, flag, o, h, l, turn)]
    values, ix, counts = np.unique(r, return_inverse=True, return_counts=True)
    up = np.bincount(ix, weights=flag)
    errors = np.cumsum(up) + (counts - up).sum() - np.cumsum(counts - up)
    boundary = values[errors.argmin()]
    distance = r - boundary
    top, bottom = np.quantile(r, [.90, .10])
    high, low = (h == h.min()) & (h != 0), (l == l.max()) & (l != 0)
    amplitudes, freq = np.unique(o[o != 0], return_counts=True)
    oc = np.where(o != 0, amplitudes[freq.argmax()] - o, 0.)
    # Counts and signs of pressure at the close. These are not price-limit flags.
    return dict(zero_distance=-boundary, flat_fraction=(distance == 0).mean(),
                high_tail=high[r >= top].mean(), low_tail=low[r <= bottom].mean(),
                up_participation=(distance > 1.).mean(), down_participation=(distance < -1.).mean(),
                overnight_gap=np.median(distance - oc),
                late_flow=np.mean(np.clip(oc, -2, 2) * (turn >= np.quantile(turn, .8))),
                boundary_error=float(errors.min() / len(r)))


def prices(splits):
    records = []
    for split in splits:
        columns = ["date_enc", "up_lag0", "feature013", "feature001", "feature002", "feature003", "feature011"]
        frame = pd.read_parquet(split + ".parquet", columns=columns)
        for d, part in frame.groupby("date_enc"):
            records.append(dict(date_enc=int(d), **price_features(part)))
    return pd.DataFrame(records).set_index("date_enc")


def prepare(train_day):
    columns = BASE + FULL + EXTRA
    return dict(center=train_day[columns].mean(), scale=train_day[columns].std().clip(lower=1e-8),
                reference={k: np.sort(train_day[k].to_numpy()) for k in [*BASE, "breadth_decay"]})


def features(day, local, fit, variant):
    if any(k in day for k in ("rate", "stay", "bounce")) or "label" in local:
        raise ValueError("Features must exclude outcomes")
    ids = day.index.get_indexer(local.date_enc)
    if ids.min() < 0:
        raise ValueError("Missing daily context")
    centered = day[sf.BREADTH].to_numpy() - fit["center"]["breadth"]
    products = centered[:, 1:] * centered[:, :-1]
    agreement = np.maximum(products.sum(1), 0.) / (np.abs(products).sum(1) + .04)
    strength = day.persistence.to_numpy()
    trend = np.tanh(np.maximum(strength, 0.) / .05)
    confidence = np.clip((strength - .025) / .075, 0., 1.) * agreement
    if variant == "adaptive_width":
        confidence = 1.
    factors = normal_scores(day, fit["reference"])
    anchor = factors[:, :3].mean(1) + .25 * confidence * trend * factors[:, 3]
    if variant == "adaptive_no_price_base":
        anchor = .25 * confidence * trend * factors[:, 3]
    # One conditional scoring function, fitted on pairs of rows. Allow stock
    # variables to change sensitivity to the context; no auxiliary day target.
    own = local[sf.NODE].to_numpy(float)
    sign = own[:, 0]
    exposure = 1. + .12 * own[:, 6] + .08 * own[:, 7] * sign
    peer = variant not in ("adaptive_no_peer", "mixed_no_peer")
    memory = local.memory.to_numpy()
    if peer:
        memory = .5 * (memory + local.peer_memory.to_numpy())
    if variant in ("adaptive_no_memory", "mixed_no_memory"):
        memory = 0.
    offset = .24 * anchor[ids] * exposure + .25 * memory + .025 * trend[ids] * sign
    add_price = variant == "adaptive_price" or (variant in MIXED and variant != "mixed_no_price")
    columns = BASE + FULL + (EXTRA if add_price else [])
    z = (day[columns] - fit["center"][columns]) / fit["scale"][columns]
    z = z.clip(-4, 4).to_numpy()
    # Reduce transfer from the mean-reverting Train sample in momentum regimes.
    transfer = np.ones_like(trend) if variant == "adaptive_plain" else 1. - trend
    if peer:
        own = np.column_stack([own, local[["ind_lead", "ana_lead", "sh_lead", "consensus"]]])
    if variant in MIXED:
        # Keep a single margin and a single optimisation. Only let the last
        # three transitions act as a prior when continuation is supported.
        level = .24 * anchor[ids]
        offset = level + trend[ids] * (.25 * memory + .025 * sign + level * (exposure - 1.))
        transfer = np.ones_like(trend) if variant == "mixed_no_transfer" else 1. - trend
        own = np.column_stack([own, local[["s1", "s2", "s3", "s4"]],
                               np.abs(own[:, 7]), own[:, 7] * own[:, 6],
                               own[:, :4] * anchor[ids, None]])
        # Removing the within-snapshot mean stops stock terms learning the
        # market intercept from repeated signed lag flags.
        means = pd.DataFrame(own).groupby(ids).transform("mean").to_numpy()
        x = np.column_stack([z[ids], own - means]) * transfer[ids, None]
        reg = np.full(x.shape[1], .10)
        reg[:len(columns)] = 4.
        return x, offset, reg
    x = np.column_stack([z[ids], own, own[:, :4] * anchor[ids, None]])
    x *= transfer[ids, None]
    reg = np.full(x.shape[1], 2.)
    reg[:len(columns)] = 4.
    return x, offset, reg


def within_pairs(y, dates, seed, size=400000):
    """Uniform date followed by a uniform positive and negative on that date."""
    rng = np.random.default_rng(seed)
    _, counts = np.unique(dates, return_counts=True)
    if np.any(np.diff(dates) < 0) or dates.max() > 249:
        raise ValueError("Expected ordered training data")
    chunks = rng.multinomial(size, np.full(len(counts), 1. / len(counts)))
    pos, neg = [], []
    start = 0
    for n, num in zip(counts, chunks):
        labels = y[start:start + n]
        pos.append(start + rng.choice(np.flatnonzero(labels == 1), size=num))
        neg.append(start + rng.choice(np.flatnonzero(labels == 0), size=num))
        start += n
    order = rng.permutation(size)
    return np.concatenate(pos)[order], np.concatenate(neg)[order]


def run(train_day, train, y, next_day, future, tags=TAGS + MIXED, seed=jr.SEED):
    cutoff = int(train.date_enc.max())
    if cutoff >= 250 or train_day.index.max() != cutoff or future.date_enc.min() <= cutoff + 1:
        raise ValueError("Check cutoff and embargo")
    if not set(tags).issubset(TAGS + MIXED):
        raise ValueError("Unknown variant")
    p, q, audit = jr.sample_pairs(y, train.date_enc.to_numpy(dtype=np.int64), seed + cutoff)
    u, v = within_pairs(y, train.date_enc.to_numpy(dtype=np.int64), seed + cutoff + 1)
    fit = prepare(train_day)
    scores = {}
    for tag in tags:
        x, h, reg = features(train_day, train, fit, tag)
        if tag in MIXED and tag != "mixed_pooled":
            # Preserve the effective regularisation on the original pooled loss.
            k = 100000 if tag == "mixed_soft" else len(u)
            w = jr.pair_logit(x, h, np.r_[p, u[:k]], np.r_[q, v[:k]], reg * len(p) / (len(p) + k))
        else:
            w = jr.pair_logit(x, h, p, q, reg)
        del x
        b, offset, _ = features(next_day, future, fit, tag)
        scores[tag] = offset + b @ w
        del b
    return scores, audit
