"""Ex-post risk controls, without building a new submission or reading Test."""

import dispersion_v12 as dm
import evaluate_v12 as review
import gates_v12 as gates
import market_evaluation as ev
import numpy as np
import pandas as pd
import stock_v12 as stock
from scipy.special import expit
from threadpoolctl import threadpool_limits


def run():
    records = []
    for key, (origin, start, end) in dm.BLOCKS.items():
        with np.load(review.LOCAL / f"experts_{origin}.npz") as f:
            keep = (f["date"] >= start) & (f["date"] <= end)
            d, y, b, u, v = [f[k][keep] for k in ("date", "label", "base", "up", "down")]
        ids = d - start
        m = stock.center(b, ids)[0]
        w = expit(m)
        scores = {
            "V8-B": b,
            "market": gates.mix(b, u, v, w, ids),
            "quarter": gates.mix(b, u, v, w, ids, alpha=0.25),
            "soft": gates.mix(b, u, v, 0.5 + (w - 0.5) / 2, ids),
            "cap": gates.mix(b, u, v, np.clip(w, 0.35, 0.65), ids),
        }
        for tag, s in scores.items():
            metric, _, _, _, daily = ev.block_metrics(y, d, s)
            if tag == "V8-B":
                ref, prior = metric, daily
            row = {k: metric[k] - ref[k] for k in ["pooled", "sparse12", "daily"]}
            diff = daily - prior
            records.append(
                dict(
                    period=key,
                    model=tag,
                    **row,
                    worst_day=daily.min(),
                    worst_delta=diff.min(),
                    bottom_decile=diff[diff <= np.quantile(diff, 0.1)].mean(),
                    daily_wins=int((diff > 0).sum()),
                )
            )
    report = pd.DataFrame(records)
    dm.save_csv(report, "risk_controls.csv")
    print(
        report[report.period.isin(review.PRIMARY)].drop(columns="period").groupby("model").mean().round(6)
    )
    print(report.query("period=='validation'").round(6).to_string(index=False))
    return report


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
