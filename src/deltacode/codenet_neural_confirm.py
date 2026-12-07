"""Frozen CodeBERT comparisons on the registered CodeNet split identities."""
from concurrent.futures import ProcessPoolExecutor
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from .codenet import SEEDS
from .codenet_confirm import CLASSES, metric, train_model
from .codenet_cohort import OUT
from .pbs import atomic_json
from .quixbugs import write_csv


def evaluate(length):
    model_name = os.environ.get("DELTACODE_ENCODER", "codebert")
    root = OUT / f"{model_name}_{length}"
    root.mkdir(exist_ok=True)
    data = pq.read_table(OUT / "cohort.parquet", columns=[
        "sample_id", "label_value", "split_group_id", "source_hash_before", "source_hash_after"])
    labels = np.array([CLASSES.index(value) for value in data["label_value"].to_pylist()])
    ids = data["sample_id"].to_pylist()
    groups = data["split_group_id"].to_pylist()
    with np.load(OUT / f"{model_name}_{length}.npz") as archive:
        keys = archive["keys"]
        values = archive["embeddings"]
    positions = []
    for side in ("before", "after"):
        desired = np.array(data[f"source_hash_{side}"].to_pylist())
        index = np.searchsorted(keys, desired)
        if (index == len(keys)).any() or not np.array_equal(keys[index], desired):
            raise ValueError("Embedding coverage differs from common cohort")
        positions.append(index)
    old, new = (values[index] for index in positions)
    del values
    metrics = []
    for seed in SEEDS:
        path = root / f"{seed}.parquet"
        marker = root / f"{seed}.json"
        if marker.exists() and path.exists():
            import json
            metrics.extend(json.loads(marker.read_text()))
            continue
        assignment = pq.read_table(OUT / str(seed) / "splits.parquet")
        if assignment["sample_id"].to_pylist() != ids:
            raise ValueError("Persisted split order differs from cohort")
        split = assignment["partition"].to_numpy()
        train, validation, test = (np.flatnonzero(split == index) for index in range(3))
        records, columns = [], []
        with threadpool_limits(2):
            for name, operation in (
                ("signed", lambda: new-old), ("absolute", lambda: np.abs(new-old)),
                ("product", lambda: new*old), ("concatenation", lambda: np.column_stack((old,new))),
            ):
                design = operation()
                model, C = train_model(name, design, labels, train, validation)
                predicted = model.predict(design[test])
                probabilities = model.predict_proba(design[test])
                records.append(dict(seed=seed, length=length, method=name, validation=len(validation),
                                    test=len(test), train=len(train), C=C,
                                    macro_f1=metric(labels[test], predicted)))
                columns.append(pa.table({
                    "sample_id": [ids[i] for i in test], "actual": labels[test], "predicted": predicted,
                    "probability": probabilities.tolist(), "group": [groups[i] for i in test],
                    "method": [name] * len(test),
                }))
                del design
        temp = path.with_suffix(".partial")
        pq.write_table(pa.concat_tables(columns), temp)
        temp.replace(path)
        atomic_json(marker, records)
        metrics.extend(records)
        print(f"length={length} seed={seed} evaluated", flush=True)
    write_csv(root / "metrics.csv", metrics)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=min(2, int(os.getenv("OMP_NUM_THREADS", "1")))) as pool:
        list(pool.map(evaluate, [256, 512]))
    atomic_json(OUT / (os.environ.get("DELTACODE_ENCODER", "codebert") + "_evaluation.json"), {"lengths": [256, 512], "seeds": SEEDS})
