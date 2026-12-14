"""Retrospective sensitivity check of unchanged V9 after the V8-A score report."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import industry_close as ic
import industry_v9 as v9
import joint_v8 as v8
import market_export as export
import market_v5 as v5

REPORT = Path("experiments/v8_score_review.json")
OBSERVED = {"V8-A": .62053, "V8-B": .64340}
OPTIONS = {"V9": "industry_joint", "V6-C": "strong_and_coherent", "V6-C + 50% V8-A": "v6c_50"}


def main():
    hashes = {}
    for key, folder in (("V8-A", v8.RESULT), ("V8-B", v9.jb.OUT)):
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        hashes[key] = export.sha256(folder / "Submission.csv")
        assert hashes[key] == manifest["submission"]["sha256"]
    candidate = v9.OUT / "Submission_V9_industry_joint.csv"
    hashes["V9"] = export.sha256(candidate)
    assert hashes["V9"] == json.loads(candidate.with_suffix(".json").read_text())["submission"]["sha256"]
    if not ic.CACHE.exists():
        ic.build()
    day, rows, local = v8.load()
    extra = pd.read_csv(ic.CACHE, index_col="date_enc")
    block, preds = v9.forecast(day.join(extra), rows, local, 50, 274)
    names = [v9.A, v9.LIVE, *OPTIONS.values()]
    values = v9.schedule_scores(block, {k: preds[k] for k in names})
    archive = json.loads(v9.RECORD.read_text(encoding="utf-8"))
    for key in names:
        np.testing.assert_allclose(values[key].mean(), archive["paired_18"][key]["mean"], rtol=0, atol=1e-10)
    loss = values[v9.LIVE] - values[v9.A]
    observed_loss = round(OBSERVED["V8-B"] - OBSERVED["V8-A"], 5)
    records = []
    for cutoff in (0., .01, .02, observed_loss, .025):
        which = loss >= cutoff
        for key, name in OPTIONS.items():
            change = (values[name] - values[v9.LIVE])[which]
            if cutoff == 0.:
                old = archive["paired_18"][name]
                np.testing.assert_allclose([(change > 0).mean(), change.mean()],
                                           [old["beat_if_A_loses"], old["mean_if_A_loses"]], atol=1e-10)
            records.append(dict(min_A_loss=cutoff, candidate=key, count=len(change),
                                mean=change.mean(), median=np.median(change), wins=int((change > 0).sum()),
                                beat_B=(change > 0).mean(), gain_00660=(change >= v9.GAP).mean(),
                                q05=np.quantile(change, .05), q95=np.quantile(change, .95)))
    table = pd.DataFrame(records)
    table.to_csv(v9.OUT / "after_v8a.csv", index=False, float_format="%.9f", lineterminator="\n")
    v5.save_json(REPORT, dict(source="Kaggle results reported by the user", scores=OBSERVED,
                              sha256=hashes, score_difference=observed_loss,
                              purpose="post-hoc sensitivity, original historical panels, no test labels or refitting on scores",
                              conditional=records))
    print(table.round(6).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
