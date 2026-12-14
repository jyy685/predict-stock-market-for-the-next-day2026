"""Do the size quartiles help beyond splitting stocks into equally sized random groups?"""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from market_models import BASE, normal_scores
import market_evaluation as ev
import market_v10 as v10
import snapshot_features as sf

TRIALS = 20


def group_widths():
    names = ["date_enc", "feature012", "feature011", "feature013", "up_lag0"]
    records = []
    for split in ("Train", "Validation"):
        for d, g in pd.read_parquet(split + ".parquet", columns=names).groupby("date_enc"):
            active = ((g.up_lag0 >= 0) & (g.feature011 != 0) & (g.feature013 != 0)).to_numpy()
            size = g.feature012.rank(pct=True).to_numpy()[active]
            values = g[["feature013", "feature011"]].to_numpy(float)[active]
            rng = np.random.default_rng(sf.SEED + int(d))
            labels = np.ceil(size * 4).astype(int) - 1
            # Keep each quartile's active count and move return/turnover jointly.
            groups = {"size4": labels,
                      "size3": np.ceil(size * 3).astype(int) - 1,
                      "size5": np.ceil(size * 5).astype(int) - 1}
            for j in range(TRIALS):
                groups[f"shuffle_{j:02}"] = rng.permutation(labels)
            for tag, group in groups.items():
                widths = np.stack([np.ptp(np.quantile(values[group == i], [.25, .75], axis=0), axis=0)
                                   for i in range(group.max() + 1)])
                records.append({"date_enc": int(d), "tag": tag,
                                **{f"x{k}": val for k, val in enumerate(widths.flatten())}})
    return pd.DataFrame(records).set_index("date_enc")


def main():
    widths = group_widths()
    raw = pd.read_parquet(sf.CACHE / "daily.parquet").loc[:274]
    truth = json.loads(v10.RECORD.read_text(encoding="utf-8"))["summary"]["size_safe"]
    results = []
    for tag, group in widths.groupby("tag"):
        x = group.drop(columns="tag").dropna(axis=1)
        np.testing.assert_array_equal(x.index, raw.index)
        metrics = []
        for start, stop in ((100, 149), (150, 199), (200, 249), (250, 274)):
            block = v10.read_frame(start)
            block = block[block.date_enc <= stop]
            new = raw.loc[start:stop]
            ref = {c: np.sort(raw.loc[:start - 2, c].to_numpy()) for c in BASE[:2]}
            old = normal_scores(new, ref).sum(1)
            ref2 = {c: np.sort(x.loc[:start - 2, c].to_numpy()) for c in x}
            replacement = normal_scores(x.loc[start:stop], ref2).mean(1) * 2
            delta = (replacement - old) / 6.
            keep = 1. - np.tanh(np.maximum(new.persistence.to_numpy(), 0.) / .05)
            change = .20 * np.tanh(delta / .20) * keep
            dates = block.date_enc.to_numpy()
            pred = block[v10.B].to_numpy() + change[dates - start]
            metrics.append(ev.block_metrics(block.label.to_numpy(), dates, pred)[0])
        results.append(dict(trial=tag, rolling=np.mean([m["pooled"] for m in metrics[:3]]),
                            sparse=np.mean([m["sparse12"] for m in metrics[:3]]),
                            worst_sparse=min(m["sparse12"] for m in metrics[:3]), val_pooled=metrics[3]["pooled"]))
    frame = pd.DataFrame(results).set_index("trial")
    for col in frame:
        np.testing.assert_allclose(frame.loc["size4", col], truth[col], rtol=0, atol=1e-10)
    frame.to_csv(v10.OUTPUT / "size_controls.csv", float_format="%.9f", lineterminator="\n")
    print(frame.tail(3))
    print("Random partition mean", frame.iloc[:TRIALS].mean())
    print("Random partitions exceeding size4", frame.iloc[:TRIALS].gt(frame.loc["size4"]).sum())


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
