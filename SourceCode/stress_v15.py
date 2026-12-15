"""Paired daily AUC and robustness checks, reading V15 historical evaluation outputs only."""
import numpy as np
import pandas as pd

import network_v15 as net


def run():
    states = pd.read_csv(net.OUT / "factor_states.csv", dtype={"period": str})
    runs = pd.read_csv(net.OUT / "factor_folds.csv", dtype={"period": str})
    tests = []
    for name in ["tilt_daily_delta", "tilt_vs_null"]:
        rolling = []
        for j, period in enumerate(net.dm.BLOCKS):
            v = states.loc[states.period == period, name].to_numpy()
            w = net.dm.bootstrap_counts(len(v), net.links.SEED + j)
            sim = w @ v / len(v)
            lo, hi = np.quantile(sim, [.025, .975])
            tests.append(dict(period=period, column=name, dates=len(v), delta=v.mean(),
                              lo95=lo, hi95=hi, median=np.median(v), positive=np.mean(v>0.),
                              drop_best_day=(v.sum()-v.max())/(len(v)-1)))
            if period in net.TRAIN:
                rolling.append(sim)
        pooled = states[states.period.isin(net.TRAIN)]
        v = pooled[name].to_numpy()
        lo, hi = np.quantile(np.mean(rolling, axis=0), [.025, .975])
        tests.append(dict(period="rolling", column=name, dates=len(v), delta=v.mean(),
                          lo95=lo, hi95=hi, median=np.median(v), positive=np.mean(v>0.),
                          drop_best_day=(v.sum()-v.max())/(len(v)-1)))
    table = pd.DataFrame(tests)
    net.dm.save_csv(table, "tilt_daily_stress.csv", net.OUT)
    print(table[table.period == "rolling"].to_string(index=False))
    metrics = ["pooled", "daily", "sparse12", "sparse6", "sparse9", "four"]
    base = runs[runs.model == net.BASE].set_index("period")[metrics]
    relatives = []
    for key, frame in runs[runs.model.str.startswith("tilt_")].groupby("model", sort=False):
        delta = frame.set_index("period")[metrics] - base
        delta.loc["rolling"] = delta.loc[net.TRAIN].mean()
        relatives.append(delta.assign(model=key).reset_index())
    net.dm.save_csv(pd.concat(relatives, ignore_index=True), "tilt_deltas.csv", net.OUT)
    np.testing.assert_allclose(states.groupby("period").tilt_daily_delta.mean().sort_index(),
                               relatives[0].set_index("period").daily.drop("rolling").sort_index(),
                               atol=2e-10, rtol=0)


if __name__ == "__main__":
    run()
