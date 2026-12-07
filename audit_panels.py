"""Read-only checks for the downloaded Kaggle panels and submission template.

Dependencies: numpy, pyarrow.
Usage: python audit_panels.py [data-directory]
"""
from collections import Counter
from pathlib import Path
import csv
import sys

import numpy as np
import pyarrow.parquet as pq

DATA = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent
FEATURES = [f"feature{i:03}" for i in range(1, 343)]
LAGS = [f"up_lag{i}" for i in range(5)]
KEYS = ["sample_id", "Stk_enc", "date_enc"]

def read_csv(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def inspect_panel(name, labeled):
    panel = pq.ParquetFile(DATA / f"{name}.parquet")
    schema = {field.name: str(field.type) for field in panel.schema_arrow}
    expected = dict.fromkeys(FEATURES, "float")
    expected.update(dict.fromkeys(LAGS, "int8"))
    expected.update({"sample_id": schema["sample_id"], "Stk_enc": "int32", "date_enc": "int32"})
    assert schema["sample_id"] in {"string", "large_string"}, name
    if labeled:
        expected["label"] = "int8"
    assert schema == expected, (name, {col: (expected.get(col), schema.get(col)) for col in set(schema) | set(expected) if expected.get(col) != schema.get(col)})

    keys = panel.read(columns=KEYS + LAGS + (["label"] if labeled else []))
    assert all(keys[col].null_count == 0 for col in KEYS), name
    ids = keys["sample_id"].to_pylist()
    dates = keys["date_enc"].to_numpy()
    stocks = keys["Stk_enc"].to_numpy()
    day_values, day_counts = np.unique(dates, return_counts=True)
    distinct_pairs = len(np.unique(np.rec.fromarrays([dates, stocks])))
    lag_counts = {
        col: sorted(Counter(keys[col].to_pylist()).items())
        for col in LAGS
    }

    labels = None
    daily_positive = None
    if labeled:
        label_values = keys["label"].to_numpy()
        labels = sorted(Counter(keys["label"].to_pylist()).items())
        if set(np.unique(label_values)) == {0, 1}:
            positions = np.searchsorted(day_values, dates)
            rates = np.bincount(positions, weights=label_values) / day_counts
            daily_positive = (float(rates.min()), float(np.median(rates)), float(rates.max()))

    zeros = Counter()
    nulls = Counter()
    nonfinite = Counter()
    minimum = np.full(len(FEATURES), np.inf)
    maximum = np.full(len(FEATURES), -np.inf)
    for batch in panel.iter_batches(batch_size=65536, columns=FEATURES):
        for index, column in enumerate(batch.columns):
            values = column.to_numpy(zero_copy_only=False)
            finite = np.isfinite(values)
            name_of_feature = FEATURES[index]
            nulls[name_of_feature] += column.null_count
            nonfinite[name_of_feature] += int((~finite).sum()) - column.null_count
            zeros[name_of_feature] += int(np.count_nonzero(values == 0))
            if finite.any():
                minimum[index] = min(minimum[index], float(np.min(values, where=finite, initial=np.inf)))
                maximum[index] = max(maximum[index], float(np.max(values, where=finite, initial=-np.inf)))

    assert panel.metadata.num_rows == len(ids), name
    print(f"\n{name}: rows={len(ids):,}, columns={len(schema)}, row_groups={panel.num_row_groups}, types={{int8, int32, {schema['sample_id']}, float32}}, stocks={len(np.unique(stocks)):,}")
    print(f"  distinct IDs={len(set(ids)):,}; blank IDs={ids.count(''):,}; distinct (date,stock)={distinct_pairs:,}")
    print(f"  dates={len(day_values)}, encoded range={day_values[0]}..{day_values[-1]}, rows/day={day_counts.min():,}..{day_counts.max():,}; encoded steps={dict(Counter(np.diff(day_values)))}")
    print(f"  labels={labels}, daily positive rate min/median/max={daily_positive}")
    print(f"  lags={lag_counts}")
    print(f"  feature Arrow nulls={nulls.total():,}, other NaN/Inf={nonfinite.total():,}, all-zero columns={[f for f in FEATURES if zeros[f] == len(ids)]}")
    print(f"  zero-heavy columns over 99%={sum(zeros[f] / len(ids) > 0.99 for f in FEATURES)}")
    print(f"  finite value range={minimum.min():.4g}..{maximum.max():.4g}, 5 highest absolute extrema={sorted(zip(FEATURES, np.maximum(np.abs(minimum), np.abs(maximum))),key=lambda pair:pair[1],reverse=True)[:5]}")
    return ids, set(day_values), set(stocks)


def main():
    _, dictionary_rows = read_csv("Feature_dictionary.csv")
    dictionary_ids = [row["feature_id"] for row in dictionary_rows]
    print("Dictionary:", len(dictionary_rows), "rows;", len(set(dictionary_ids)), "unique feature IDs;", "exact match =", set(dictionary_ids) == set(FEATURES))
    print("Dictionary groups:", dict(Counter(row["category"] for row in dictionary_rows)))
    print("Dictionary availability:", dict(Counter(row["availability_rule"] for row in dictionary_rows)))
    print("Dictionary preprocessing:", dict(Counter(row["preprocessing"] for row in dictionary_rows)))

    results = {name: inspect_panel(name, labeled) for name, labeled in (("Train", True), ("Validation", True), ("Test", False))}
    for left, right in (("Train", "Validation"), ("Train", "Test"), ("Validation", "Test")):
        left_ids, left_dates, left_stocks = results[left]
        right_ids, right_dates, right_stocks = results[right]
        print(f"{left} / {right}: shared sample IDs={len(set(left_ids) & set(right_ids))}; shared dates={len(left_dates & right_dates)}; ordered={max(left_dates) < min(right_dates)}; shared stocks={len(left_stocks & right_stocks)}")

    template_header, template = read_csv("Submission_sample.csv")
    template_ids = [row["sample_id"] for row in template]
    test_ids = results["Test"][0]
    print(f"Template: {template_header}; {len(template_ids):,} rows; distinct IDs={len(set(template_ids)):,}; blank IDs={template_ids.count('')}; Test only={len(set(test_ids) - set(template_ids))}; template only={len(set(template_ids) - set(test_ids))}; same order={template_ids == test_ids}; label placeholders={sorted(set(row['label'] for row in template))}")

    relation = pq.ParquetFile(DATA / "Relation.parquet")
    print(f"Relation: {relation.metadata.num_rows:,} rows; {relation.num_row_groups} row groups; schema={dict((col.name,str(col.type)) for col in relation.schema_arrow)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()

