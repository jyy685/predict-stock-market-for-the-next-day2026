"""Check full Train-only fitting. This script never loads an evaluation panel or writes a model."""
import gc
import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
from threadpoolctl import threadpool_limits

import audit_v27 as audit
import dispersion_v12 as dm
import inference_v27 as api
import ordinal_v27 as model
import targets_v27 as tx


def run():
    feature = model.nodes("Train")
    source = tx.prefix(249)
    if source.loc[source.date_enc==249,"label"].notna().any():
        raise ValueError("The terminal label must be absent")
    records = []
    for name in ["ordinal20","binary20"]:
        ready = api.fit(feature,source,name)
        training = ready.fitted
        if training.stop!=249 or training.audit["feature_end"]!=248:
            raise ValueError("Unexpected operational cutoff")
        models = training.ordinal if name=="ordinal20" else [training.binary]
        for estimator in models:
            if estimator.n_features_in_!=len(model.INPUTS) or estimator.feature_name_!=model.INPUTS:
                raise ValueError("Unexpected feature set")
        records.append(dict(model=name,feature_end=248,source_end=249,rows=training.audit["eligible"],
                            days=training.audit["input_days"],features=len(model.INPUTS),models=len(models),
                            min_trees=min(m.n_estimators_ for m in models),
                            max_trees=max(m.n_estimators_ for m in models)))
        print(name,records[-1],flush=True)
        del ready,training,models
        gc.collect()
    tx.save(pd.DataFrame(records),"full_train.csv")
    record=json.loads(tx.RECORD.read_text(encoding="utf-8"))
    record["full_train_check"] = records
    for path in [Path(__file__),Path(audit.__file__)]:
        record["sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    dm.save_json(tx.RECORD,record)


if __name__=="__main__":
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with threadpool_limits(limits=3):
        run()
