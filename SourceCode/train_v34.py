"""按已固定的协议重算 Train 的估值偏好增量。"""
import os
for variable in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[variable] = "2"

import json
import sys
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path

from threadpoolctl import threadpool_limits

from calibrate_v34 import OUT, CACHE, MANIFEST, SEED, TRAIN, save
from style_v34 import extract
from eval_v34 import evaluate
from diagnose_v34 import pressure, sensitivity, coverage_scope

PROTOCOL = "ab3c2c9f5ffd80258d490b90f1c6664c9d3ca474352aeafcfe2e0e90e03cee36"


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def hashes(paths):
    return {p.as_posix():digest(p) for p in paths}


def archive(tables):
    summary = tables["summary"]
    helper = ["stock_v28","eval_v28","evaluation_v22","features_v22","market_evaluation",
              "evaluate_v12","dispersion_v12"]
    files = [Path("SourceCode")/f"{name}_v34.py" for name in
             ("calibrate","style","model","eval","diagnose","train")]
    files.extend(Path("SourceCode")/(name+".py") for name in helper)
    files.extend([OUT/"protocol.md",CACHE/"Train_style.npz"])
    files.extend(OUT/(key+".csv") for key in
                 ("Train_style","calibration","calibration_days","zero_sensitivity",*tables.keys()))
    inputs = [Path("Train.parquet"),Path("Feature_dictionary.csv"),
              Path("outputs/v14/Train_features.parquet"),
              *[Path("outputs/v21")/(key+".npz") for key in TRAIN]]
    screen = summary.loc[summary.train_screen,"model"].tolist()
    document = dict(version="V34",title="估值偏好与近期赢家",reference="V21",seed=SEED,
                    bootstrap_reps=3000,conditional_permutations=100,block=5,
                    train_days=250,uses_test=False,uses_validation=False,uses_external_data=False,
                    uses_annual_reports=False,zero_calibration_last=73,last_fit_day=198,
                    windows={k:dict(origin=o,fit_end=o-2,start=a,end=b) for k,(o,a,b) in TRAIN.items()},
                    candidates=["V21+A","V21+J"],screened=screen,
                    decision="训练门槛未通过，保留验证集" if not screen else "封存训练结果后单独核验",
                    script_versions={k:version(k) for k in
                                     ("numpy","pandas","scipy","scikit-learn","pyarrow","threadpoolctl")},
                    python=sys.version.split()[0],inputs=hashes(inputs),frozen_hash=hashes(files),
                    rolling=json.loads(summary.to_json(orient="records",double_precision=14)))
    MANIFEST.parent.mkdir(exist_ok=True,parents=True)
    MANIFEST.write_text(json.dumps(document,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    print("V34 passed training screen",screen,flush=True)


def run():
    if digest(OUT/"protocol.md")!=PROTOCOL:
        raise ValueError("Protocol does not match the frozen pre-analysis file")
    days,noise,dates,y = extract()
    print("V34 within-style sample",int(days.used.sum()),"observations",flush=True)
    tables = evaluate(days,noise,dates,y)
    tables["pressure"] = pressure(days)
    tables["anchor_check"] = sensitivity(days)
    tables["coverage_scope"] = coverage_scope(days,tables["shifts"],dates,y)
    for name,table in tables.items():
        save(table,name)
    archive(tables)
    print(tables["summary"][["model","pooled","delta_pooled","delta_sparse12","delta_long12",
                             "four","frozen_sparse","offset","offset_long","train_screen"]]
          .round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        run()
