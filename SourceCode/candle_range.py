"""Infer dimensionless candle proportions independently within each snapshot."""
import numpy as np
import pandas as pd

from snapshot_features import rank

LEVEL = ["location", "body_share", "near_high", "near_low", "location_median", "reversal"]
REJECTION = ["upper_mean", "lower_mean", "upper_long", "lower_long", "up_fade", "down_bounce"]
SHAPE = ["range_iqr", "body_iqr", "top_iqr", "bottom_iqr", "range_tail", "thin_body"]
FLOW = ["hot_location", "hot_rejection", "large_location", "size_rejection", "hot_range", "wide_location"]
COLUMNS = ["date_enc", "feature001", "feature002", "feature003", "feature011", "feature012", "up_lag0"]


def envelope(move, extent):
    # extent / move has a lower bound; repeated values at that bound
    # correspond to observations whose open equals the day's high or low.
    valid = (move > .1) & (extent > 0)
    ratio = extent[valid] / move[valid]
    if not len(ratio):
        return np.nan, 0
    edge = np.quantile(ratio, .01)
    tied = ratio[np.isclose(ratio, edge, rtol=1e-5, atol=1e-6)]
    if len(tied) < 3:
        tied = ratio[np.isclose(ratio, ratio.min(), rtol=1e-5, atol=1e-6)]
    return float(np.median(tied)), int(len(tied))


def geometry(o, h, l):
    values, counts = np.unique(o, return_counts=True)
    flat = (h == h.min()) & (l == l.max())
    anchor = float(np.median(o[flat])) if flat.any() else float(values[counts.argmax()])
    move = o - anchor
    top, bottom = h - h.min(), l.max() - l
    a, na = envelope(move, top)
    b, nb = envelope(-move, bottom)
    if min(na, nb) < 3 or not np.isfinite([a, b]).all() or min(a, b) <= 0:
        raise ValueError(f"Unreliable high/open or low/open calibration: {na}, {nb}")
    # All quantities now use the same units of the standardised O/C column.
    hi, lo = top / a, bottom / b
    upper = hi - np.maximum(move, 0.)
    lower = lo - np.maximum(-move, 0.)
    valid = (hi + lo > 1e-6) & (upper >= -1e-5) & (lower >= -1e-5)
    info = dict(high_matches=na, low_matches=nb, flat_count=int(flat.sum()),
                invalid_count=int((~valid & ~flat).sum()), usable=int(valid.sum()))
    return valid, hi[valid], lo[valid], -move[valid], upper[valid].clip(0), lower[valid].clip(0), info


def spread(x):
    return np.ptp(np.quantile(x, [.25, .75])) / max(x.std(), 1e-9)


def summarize(g):
    o, h, l, turn, size, flag = g[COLUMNS[1:]].to_numpy(float).T
    active = (o != 0) & (h != 0) & (l != 0)
    valid, hi, lo, body, upper, lower, stats = geometry(o[active], h[active], l[active])
    total = hi + lo
    location = (lo - hi) / total
    body_frac, u, v = body / total, upper / total, lower / total
    np.testing.assert_allclose(u + v + abs(body_frac), 1., atol=1e-4, rtol=0)
    tr, sr = [rank(a[active][valid]) for a in (turn, size)]
    direction = flag[active][valid]
    hot, large = tr > .8, sr > .8
    wide = total >= np.quantile(total, .8)
    up, down = direction == 1, direction == 0
    if not (up.any() and down.any() and hot.any() and large.any()):
        raise ValueError("Empty conditional group")
    rejection = v - u
    return dict(**stats, location=location.mean(), body_share=body_frac.mean(),
                near_high=np.mean(location >= .8), near_low=np.mean(location <= -.8),
                location_median=np.median(location), reversal=np.mean(body_frac * (2 * direction - 1) * (direction >= 0)),
                upper_mean=u.mean(), lower_mean=v.mean(), upper_long=np.mean(u > .5),
                lower_long=np.mean(v > .5), up_fade=u[up].mean(), down_bounce=v[down].mean(),
                range_iqr=spread(total), body_iqr=spread(body), top_iqr=spread(upper),
                bottom_iqr=spread(lower), range_tail=np.quantile(total, .9) / np.median(total),
                thin_body=np.mean(abs(body_frac) < .15), hot_location=location[hot].mean() - location.mean(),
                hot_rejection=rejection[hot].mean() - rejection.mean(),
                large_location=location[large].mean() - location.mean(),
                size_rejection=rejection[large].mean() - rejection.mean(),
                hot_range=np.median(total[hot]) / np.median(total),
                wide_location=location[wide].mean() - location.mean())


def features(splits):
    out = []
    for split in splits:
        panel = pd.read_parquet(split + ".parquet", columns=COLUMNS)
        for date, g in panel.groupby("date_enc"):
            try:
                out.append(dict(date_enc=int(date), **summarize(g)))
            except (ValueError, AssertionError) as exc:
                raise ValueError(f"Check snapshot {date}: {exc}") from exc
    result = pd.DataFrame(out).set_index("date_enc")
    assert result.index.is_unique and np.isfinite(result).all().all()
    return result
