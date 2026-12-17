"""复现 V28，固定为 Train。所有候选均按预先登记的标准检验。"""
import os
for variable in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[variable] = "2"

import json
import sys
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path

from threadpoolctl import threadpool_limits

from events_v28 import load, save, OUT, CACHE, MANIFEST, SEED, TRAIN
from eval_v28 import train_evaluation
from stock_v28 import matched, stock_summary
from diagnose_v28 import coverage, support

PROTOCOL = "08001ff77872f2966bb369abfe488f1eb25678b325ec22faf23b70cd236d0d95"


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def hashes(paths):
    return {p.as_posix():digest(p) for p in paths}


def manifest(days,panel,tables,stock):
    summary = tables["summary"]
    helpers = ["price_v14","candle_range","market_evaluation","dispersion_v12",
               "evaluate_v12","evaluation_v22","features_v22","grid_v19"]
    files = [Path("SourceCode")/f"{tag}_v28.py" for tag in
             ("train","events","model","stock","eval","diagnose")]
    files.extend(Path("SourceCode")/(tag+".py") for tag in helpers)
    files.extend([OUT/"protocol.md",OUT/"Train_events.csv",CACHE/"Train_events.npz"])
    files.extend(OUT/(key+".csv") for key in tables)
    inputs = [Path("Train.parquet"),Path("outputs/v19/Train_node.parquet"),
              *[Path("outputs/v21")/(key+".npz") for key in TRAIN]]
    screen = summary.loc[summary.train_screen,"model"].tolist()
    document = dict(version="V28",title="极端价位触及与收盘留存",reference="V21",
                    seed=SEED,bootstrap_reps=3000,sign_flips=100,block=5,
                    train_rows=len(panel["label"]),train_days=len(days),uses_test=False,
                    uses_validation=False,uses_external_data=False,train_only=True,
                    last_fit_day=max(o-2 for o,_,_ in TRAIN.values()),
                    windows={k:dict(origin=o,fit_end=o-2,start=a,end=b) for k,(o,a,b) in TRAIN.items()},
                    stock_trigger=stock,screened=screen,
                    decision="训练期筛选未通过，保留验证集" if not screen else "仅封存训练结果",
                    script_versions={k:version(k) for k in
                                     ("numpy","pandas","scipy","scikit-learn","pyarrow","threadpoolctl")},
                    python=sys.version.split()[0],inputs=hashes(inputs),frozen_hash=hashes(files),
                    rolling=json.loads(summary.to_json(orient="records",double_precision=14)))
    MANIFEST.parent.mkdir(exist_ok=True,parents=True)
    text = json.dumps(document,indent=2,ensure_ascii=False,allow_nan=False)+"\n"
    MANIFEST.write_text(text,encoding="utf-8")
    print("Train gate",screen,"stock trigger",stock,flush=True)


def run():
    if digest(OUT/"protocol.md")!=PROTOCOL:
        raise ValueError("V28 protocol has changed")
    days,panel = load()
    print("Training event coverage",int(days.valid.sum()),"rows",flush=True)
    records = matched(panel)
    stock_rows,trigger = stock_summary(records)
    tables = train_evaluation(days,panel,trigger)
    tables.update(coverage=coverage(days),stock_day=records,stock_summary=stock_rows,
                  control_support=support(records))
    for key,table in tables.items():
        save(table,key+".csv")
    manifest(days,panel,tables,trigger)
    print(tables["summary"][["model","pooled","delta_pooled","delta_sparse12","delta_long12",
                             "four","frozen_sparse","offset","offset_long","train_screen"]]
          .round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        run()
