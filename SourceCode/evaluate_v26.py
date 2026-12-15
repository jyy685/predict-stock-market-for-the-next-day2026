"""V26, estimate a short-lived autocorrelation state from observed direction flags."""

import argparse
import json
from pathlib import Path

import dispersion_v12 as dm
import evaluate_v25 as ev
import market_export as export
import numpy as np
import pandas as pd
import state_v26 as m
from threadpoolctl import threadpool_limits

OUT = Path("Results/V26")
LOG = Path("experiments/state_v26.json")


def take(data, a, b):
    return tuple(seq[a:b] for seq in data)


def main(validation=False):
    sources = [OUT / "protocol.md", Path(m.__file__), Path(ev.__file__), Path(__file__)]
    freeze = {f.resolve().relative_to(Path.cwd()).as_posix(): export.sha256(f) for f in sources}
    if validation and freeze != json.loads((OUT / "lock.json").read_text(encoding="utf-8")):
        raise ValueError("Frozen configuration missing or changed")
    sequence, shuffled = m.panels(validation)
    records = []
    fits = []
    details = []
    sim = []
    for key in ev.TRAIN_PERIODS + (ev.VALID_PERIODS if validation else []):
        origin, a, b = ev.PERIODS[key]
        dates, y, base = ev.archive(key)
        model = m.fit(*take(sequence, 0, origin - 1))
        scores, post = model.predict(take(sequence, a, b + 1), take(shuffled, a, b + 1))
        fits.append(
            dict(
                period=key,
                last_used=origin - 2,
                points=origin - 1,
                mu_neg=model.means[0],
                mu_neutral=model.means[1],
                mu_pos=model.means[2],
                slope=model.slope,
            )
        )
        pred = {ev.REFERENCE: base}
        for k, w in scores.items():
            pred[k] = base + 0.2 * w[dates - a]
            pred["only_" + k] = w
        res, _, unc = ev.paired(pred, dates, y, key)
        records.extend(res)
        if key in ev.PRIMARY:
            sim.append(unc)
        details.append(
            pd.DataFrame(
                dict(
                    period=key,
                    date_enc=np.arange(a, b + 1),
                    prob_minus=post[:, 0],
                    prob_zero=post[:, 1],
                    prob_plus=post[:, 2],
                    **scores,
                )
            )
        )
    full = pd.DataFrame(records)
    avg = ev.summarize(full, sim, validation)
    print(avg.set_index("model").round(6).to_string())
    if not validation:
        dm.save_csv(avg, "train.csv", OUT)
        dm.save_json(OUT / "lock.json", freeze)
        return
    train = pd.read_csv(OUT / "train.csv")
    pd.testing.assert_frame_equal(avg[train.columns], train, check_exact=False, rtol=1e-8, atol=1e-9)
    for name, df in [
        ("folds", full),
        ("summary", avg),
        ("fits", pd.DataFrame(fits)),
        ("signals", pd.concat(details)),
    ]:
        dm.save_csv(df, name + ".csv", OUT)
    dm.save_json(
        LOG,
        dict(
            reference=ev.REFERENCE,
            primary="learned",
            source_sha256=freeze,
            weight=0.2,
            history=ev.PERIODS,
            final_fit=False,
            passing_checks=avg.model[avg.passed].tolist(),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", action="store_true")
    with threadpool_limits(limits=2):
        main(parser.parse_args().validation)
