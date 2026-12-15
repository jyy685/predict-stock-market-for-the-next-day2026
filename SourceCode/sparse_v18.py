"""Complete the V18 fixed-origin historical sparse comparison, without using Test."""

import dispersion_v12 as dm
import numpy as np
import paired_v18 as pair
import pandas as pd
import public_v12 as public
import stress_v14 as stress
from threadpoolctl import threadpool_limits


def run():
    data, y = pair.sens.read_panels(True)
    obs = data.cut(50, 274)
    truth = y[obs.keys.index]
    with np.load(pair.price.CACHE / "early.npz") as f:
        np.testing.assert_array_equal(obs.keys.date_enc, f["date"])
        np.testing.assert_array_equal(truth, f["label"])
        fit = pair.vr.get_fit(data, y, 50)
        scores = pair.combine(f["V12"], f["nongraph"], f["flow"], obs, fit)
    frame = obs.keys[["date_enc"]].copy().assign(label=truth)
    rng = np.random.default_rng(dm.SEED + 321)
    rows = []
    for name, m, n in [("train16", 200, 16), ("historical18", 225, 18)]:
        ix = obs.idx < m
        forecasts = {k: v[ix] for k, v in scores.items() if k in pair.NAMES + ["w25"]}
        schedule = stress.sample_dates(rng, m, n, 5000, 5)
        estimates = public.parts_by_day(frame.loc[ix], forecasts, *schedule)
        for base in ["V12", "price", "response"]:
            for model in ["paired", "w25"]:
                delta = estimates[model] - estimates[base]
                for j, subset in enumerate(["all", "public", "private"]):
                    diff = delta[:, j]
                    low, high = np.quantile(diff, [0.05, 0.95])
                    rows.append(
                        dict(
                            period=name,
                            model=model,
                            reference=base,
                            subset=subset,
                            gain=diff.mean(),
                            win=(diff > 0).mean(),
                            low=low,
                            high=high,
                        )
                    )
    report = pd.DataFrame(rows)
    dm.save_csv(report, "sparse.csv", pair.OUT)
    print(report[report.subset == "all"].round(6).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
