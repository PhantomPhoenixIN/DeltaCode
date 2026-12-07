"""Temporal and connected-group holdouts on original CodeNet submission times."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from .codenet_cohort import HASH_FIELDS
from .codenet_confirm import CLASSES, bootstrap, metric
from .codenet_family import COHORT, FEATURE_NAMES
from .codenet_transfer import learner
from .pbs import ROOT, atomic_json, file_digest
from .representation import FEATURES

YEARS = (2018, 2019, 2020)
OUT = COHORT / "temporal"


def run_window(year, identity):
    target = OUT / f"{year}.json"
    if target.is_file():
        data = json.loads(target.read_text())
        if data["identity"] == identity:
            return
    table = pq.read_table(COHORT / "cohort.parquet", columns=[
        "sample_id", "split_group_id", "label_value", "lengths", "vector",
        "timestamp_before", "timestamp_after", *HASH_FIELDS,
    ])
    before, after = (np.array(table[f"timestamp_{side}"].to_pylist(), dtype=np.int64)
                     for side in ("before", "after"))
    if (before > after).any():
        raise ValueError("Frozen cohort contains reversed timestamps")
    cutoff = int(datetime(year, 1, 1, tzinfo=timezone.utc).timestamp())
    group_names = np.array(table["split_group_id"].to_pylist())
    groups, inverse = np.unique(group_names, return_inverse=True)
    first = np.full(len(groups), np.iinfo(np.int64).max)
    np.minimum.at(first, inverse, before)
    train = np.flatnonzero(after < cutoff)
    test = np.flatnonzero(first[inverse] >= cutoff)
    if np.intersect1d(group_names[train], group_names[test]).size:
        raise ValueError("Group leakage across temporal partition")
    train_endpoints, test_endpoints = set(), set()
    for field in HASH_FIELDS:
        endpoint = np.array(table[field].to_pylist())
        train_endpoints.update(endpoint[train])
        test_endpoints.update(endpoint[test])
    if train_endpoints & test_endpoints:
        raise ValueError("Endpoint leakage across temporal partition")
    labels = np.array([CLASSES.index(value) for value in table["label_value"].to_pylist()])
    if any(len(set(labels[part])) != len(CLASSES) for part in (train, test)):
        raise ValueError("A temporal partition lacks class support")
    matrix = table["vector"].combine_chunks().values.to_numpy().reshape(-1, len(FEATURE_NAMES))
    lengths = table["lengths"].combine_chunks().values.to_numpy().reshape(-1, 3)
    signed = matrix[:, :len(FEATURES)]
    designs = {"length": lengths, "signed": signed, "absolute": abs(signed), "full": matrix}
    with threadpool_limits(1):
        predictions = {name: learner(value, labels, train).predict(value[test])
                       for name, value in designs.items()}
        comparison = bootstrap(year, labels[test], predictions["signed"],
                               predictions["absolute"], group_names[test])
    ids = table["sample_id"].to_pylist()
    atomic_json(target, {
        "identity": identity, "year": year, "cutoff_epoch_utc": cutoff,
        "train": len(train), "test": len(test), "withheld": len(labels) - len(train) - len(test),
        "train_groups": len(set(group_names[train])),
        "train_class_support": np.bincount(labels[train], minlength=len(CLASSES)).tolist(),
        "test_class_support": np.bincount(labels[test], minlength=len(CLASSES)).tolist(),
        "metrics": {name: metric(labels[test], values) for name, values in predictions.items()},
        "directional_contrast": comparison,
        "test_predictions": {
            "sample_id": [ids[i] for i in test], "actual": labels[test].tolist(),
            **{name: values.tolist() for name, values in predictions.items()},
        },
    })
    print(f"year={year} train={len(train)} test={len(test)}", flush=True)


def run():
    OUT.mkdir(exist_ok=True)
    identity = {
        "cohort": file_digest(COHORT / "cohort.parquet"),
        "plan": file_digest(ROOT / "configs/experiments/codenet_temporal.md"),
        "program": file_digest(Path(__file__)),
        "learner": file_digest(ROOT / "src/deltacode/codenet_transfer.py"),
    }
    workers = int(os.getenv("DELTACODE_TEMPORAL_WORKERS", "1"))
    print(f"years={YEARS} workers={workers} output={OUT} inputs={identity}", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run_window, YEARS, [identity] * len(YEARS)))
    results = [json.loads((OUT / f"{year}.json").read_text()) for year in YEARS]
    atomic_json(OUT / "evaluation.json", {
        "primary_year": 2019, "classes": CLASSES, "identity": identity,
        "windows": [{k: v for k, v in result.items() if k != "test_predictions"} for result in results],
    })
    print(f"RUN_STATUS=SUCCESS path={OUT / 'evaluation.json'}", flush=True)


if __name__ == "__main__":
    run()
