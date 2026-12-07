"""Evaluate archived frozen embeddings and static fusion on identical CodeNet folds."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from deltacode.codenet_confirm import bootstrap
from deltacode.extension_v1.cohort import CLASSES, DATASET, HISTORICAL, OUT, provenance, split_assignment
from deltacode.extension_v1.design import matrices
from deltacode.extension_v1.evaluate import metrics
from deltacode.pbs import ROOT, STATE, atomic_json, file_digest, read_plan
from extension_v2_direction_grid import fit

CONFIG = ROOT / "configs/extension_v2/full_fusion.json"
OUTPUT = ROOT / "results/extension_v2/full_fusion"


def load_signed(path, index):
    stage, = (stage for stage in read_plan(ROOT / "configs/experiments/confirmatory_v2.json").values()
              if str(path.relative_to(ROOT)) in stage["outputs"])
    receipt = json.loads((STATE / f"{stage['id']}.receipt.json").read_text())
    digest = file_digest(path)
    if receipt["id"] != stage["id"] or receipt["outputs"][str(path.relative_to(ROOT))] != digest:
        raise ValueError(f"Invalid encoder cache {path}")
    with np.load(path, allow_pickle=False) as data:
        keys, values = data["keys"], data["embeddings"]
    positions = []
    for side in ("before", "after"):
        expected = np.asarray(index[f"source_hash_{side}"])
        found = np.searchsorted(keys, expected)
        if np.any(found == len(keys)) or not np.array_equal(keys[found], expected):
            raise ValueError(f"Missing endpoint support in {path}")
        positions.append(found)
    signed = np.empty((len(positions[0]), values.shape[1]), dtype=np.float32)
    for offset in range(0, len(signed), 4096):
        rows = slice(offset, offset + 4096)
        signed[rows] = values[positions[1][rows]] - values[positions[0][rows]]
    return signed, digest


def arm(target, name, matrix, labels, train, val, test, ids, groups, config, identity):
    marker = target / f"{name}.json"
    path = marker.with_suffix(".parquet")
    if marker.is_file():
        record = json.loads(marker.read_text())
        if record["identity"] != identity or file_digest(path) != record["prediction_sha256"]:
            raise ValueError(f"Incompatible fusion checkpoint {marker}")
        pred = pq.read_table(path, columns=["predicted"])["predicted"].to_numpy()
        return record, pred
    model, params, trials = fit(matrix, labels, train, val, name, config, identity["seed"])
    pred = model.predict(matrix[test])
    prob = model.predict_proba(matrix[test])
    if not np.isfinite(prob).all() or not np.allclose(prob.sum(axis=1), 1):
        raise ValueError(f"Invalid probabilities in {name}")
    temp = path.with_suffix(".partial")
    pq.write_table(pa.table({"sample_id": ids, "group": groups, "actual": labels[test],
                             "predicted": pred, "probability": prob.tolist()}), temp)
    temp.replace(path)
    record = {"identity": identity, "method": name, "features": matrix.shape[1], "params": params,
              "trials": trials, "metrics": metrics(labels[test], pred, prob),
              "prediction_path": str(path.relative_to(ROOT)), "prediction_sha256": file_digest(path)}
    atomic_json(marker, record)
    return record, pred


def run(encoder, benchmark):
    config = json.loads(CONFIG.read_text())
    index, features = matrices()
    l5, legacy = features["l5"], features["legacy_full"]
    del features
    path = HISTORICAL / f"{encoder}_{config['tokens']}.npz"
    neural, digest = load_signed(path, index)
    lengths = pq.read_table(DATASET, columns=["lengths"])["lengths"].combine_chunks().values.to_numpy()
    length = lengths.reshape(len(neural), 3).astype(np.float32)
    noise = np.random.default_rng(config["noise_seed"]).standard_normal(l5.shape, dtype=np.float32)
    extras = {"legacy_hybrid": legacy, "l5_hybrid": l5, "length_hybrid": length, "noise_hybrid": noise}
    labels = np.array([CLASSES.index(value) for value in index["label_value"]])
    target = OUTPUT / encoder
    if benchmark:
        seed = config["split_seeds"][0]
        partition = split_assignment(index, seed)
        rng = np.random.default_rng(seed)
        train, val = (rng.choice(np.flatnonzero(partition == group), size=size, replace=False)
                      for group, size in ((0, 12000), (1, 6000)))
        chosen = np.concatenate((train, val))
        matrix = np.column_stack((neural[chosen], l5[chosen]))
        start = time.monotonic()
        _, _, trials = fit(matrix, labels[chosen], np.arange(len(train)),
                           np.arange(len(train), len(chosen)), "l5_hybrid", config, seed)
        print(json.dumps({"encoder": encoder, "train": len(train), "validation": len(val),
                          "test_rows": 0, "trials": trials, "seconds": time.monotonic() - start}), flush=True)
        return
    common = {**provenance(), "plan_sha256": file_digest(CONFIG), "encoder_npz_sha256": digest,
              "static_sha256": file_digest(OUT / "static/complete.json"), "encoder": encoder,
              "program_sha256": file_digest(Path(__file__)),
              "fit_program_sha256": file_digest(ROOT / "scripts/extension_v2_direction_grid.py")}
    folds = {}
    for seed in config["split_seeds"]:
        directory = target / str(seed)
        directory.mkdir(parents=True, exist_ok=True)
        partition = split_assignment(index, seed)
        train, val, test = (np.flatnonzero(partition == group) for group in range(3))
        ids = [index["sample_id"][i] for i in test]
        groups = [index["split_group_id"][i] for i in test]
        identity = {**common, "seed": seed}
        cells, predictions = {}, {}
        for name in config["methods"]:
            matrix = neural if name == "neural" else np.column_stack((neural, extras[name]))
            record, pred = arm(directory, name, matrix, labels, train, val, test, ids, groups, config, identity)
            cells[name], predictions[name] = record, pred
            del matrix
            print(f"{encoder} {seed} {name} macro-F1={record['metrics']['macro_f1']:.5f}", flush=True)
        contrasts = [{"a": a, "b": b, **bootstrap(seed, labels[test], predictions[a], predictions[b], groups),
                      "log_loss_gain": cells[b]["metrics"]["log_loss"] - cells[a]["metrics"]["log_loss"]}
                     for a, b in config["contrasts"]]
        marker = directory / "complete.json"
        atomic_json(marker, {"identity": identity, "support": [len(train), len(val), len(test)],
                             "contrasts": contrasts, "cells": {name: data["prediction_sha256"]
                                                               for name, data in cells.items()}})
        folds[str(seed)] = file_digest(marker)
    atomic_json(target / "complete.json", {"identity": common, "folds": folds, "pbs_job": os.getenv("PBS_JOBID")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    config = json.loads(CONFIG.read_text())
    parser.add_argument("encoder", choices=config["encoders"])
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / f"{args.encoder}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.encoder, args.benchmark)
