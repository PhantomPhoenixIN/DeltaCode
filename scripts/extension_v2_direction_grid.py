"""Run validation-selected directional controls against frozen archive fits."""
import argparse
from contextlib import nullcontext
import fcntl
import json
import os
from pathlib import Path
import time
import warnings

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning

from deltacode.codenet_confirm import bootstrap, metric
from deltacode.extension_v1.cohort import CLASSES, DATASET, OUT, SEEDS, SPLIT_FILES, load_index, split_assignment
from deltacode.extension_v1.evaluate import learner, metrics
from deltacode.pbs import ROOT, atomic_json, file_digest

CONFIG = ROOT / "configs/extension_v2/direction_grid.json"
DESTINATION = ROOT / "results/extension_v2/direction_grid"


def designs(vector, lengths, noise_seed):
    signed, relative, gross = vector[:, :45], vector[:, 45:90], vector[:, 90:]
    old, new = gross[:, :45], gross[:, 45:]
    if not np.array_equal(new - old, signed):
        raise ValueError("Observed gross event changes disagree with signed net counts")
    rng = np.random.default_rng(noise_seed)
    noise = rng.standard_normal((len(vector), 20), dtype=np.float32)
    return {
        "prior": np.zeros((len(vector), 1), dtype=np.float32), "length": lengths,
        "signed_channels": np.column_stack((np.maximum(signed, 0), np.maximum(-signed, 0))),
        "relative_signed": relative, "relative_absolute": np.abs(relative), "gross_channels": gross,
        "legacy_full_noise": np.column_stack((vector, noise)),
    }


def training_data():
    table = pq.read_table(DATASET, columns=["vector", "lengths"])
    return tuple(table[name].combine_chunks().values.to_numpy().reshape(len(table), -1)
                 for name in ("vector", "lengths"))


def fit(matrix, labels, train, validation, name, config, seed):
    candidates = [{}] if name == "prior" else config["grid"]
    selected, trials = None, []
    for params in candidates:
        model = DummyClassifier(strategy="prior") if name == "prior" else learner(config["learner"], seed, params)
        started = time.monotonic()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(matrix[train], labels[train])
        score = metric(labels[validation], model.predict(matrix[validation]))
        trials.append({"params": params, "validation_macro_f1": score, "fit_seconds": time.monotonic() - started,
                       "warnings": [str(item.message) for item in caught]})
        if selected is None or score > selected[0]:
            selected = (score, model, params)
    return selected[1], selected[2], trials


def archive_predictions(seed, config, samples, labels, groups):
    path = OUT / "factorial" / str(seed) / config["learner"] / "complete.json"
    archive = json.loads(path.read_text())
    records = {}
    for name in config["archived_methods"]:
        file = path.parent / f"{name}.parquet"
        if file_digest(file) != archive["cells"][name]:
            raise ValueError(f"Invalid archived predictions: {file}")
        table = pq.read_table(file, columns=["sample_id", "actual", "group", "predicted", "probability"])
        if (table["sample_id"].to_pylist() != samples or table["group"].to_pylist() != groups
                or not np.array_equal(table["actual"].to_numpy(), labels)):
            raise ValueError(f"Archived prediction alignment failed: {file}")
        result = json.loads(file.with_suffix(".json").read_text())
        records[name] = {"predicted": table["predicted"].to_numpy(), "metrics": result["test"],
                         "features": result["features"], "prediction_sha256": archive["cells"][name],
                         "prediction_path": str(file.relative_to(ROOT))}
    return records


def run(seed, benchmark):
    config = json.loads(CONFIG.read_text())
    index = load_index()
    assignment = split_assignment(index, seed)
    train, val, test = (np.flatnonzero(assignment == partition) for partition in range(3))
    labels = np.asarray([CLASSES.index(value) for value in index["label_value"]])
    vectors, lengths = training_data()
    matrices = designs(vectors, lengths, config["noise_seed"])
    if benchmark:
        # Each subsample is drawn only inside its frozen partition.
        rng = np.random.default_rng(seed)
        for size in (2000, 12000):
            fit_rows = rng.choice(train, size=size, replace=False)
            val_rows = rng.choice(val, size=min(size // 2, len(val)), replace=False)
            _, _, trials = fit(matrices["legacy_full_noise"], labels, fit_rows, val_rows,
                               "legacy_full_noise", config, seed)
            print(json.dumps({"train": size, "validation": len(val_rows), "trials": trials}), flush=True)
        return
    identity = {"cohort_sha256": file_digest(DATASET), "split_sha256": file_digest(SPLIT_FILES[seed]),
                "config_sha256": file_digest(CONFIG), "program_sha256": file_digest(Path(__file__)),
                "seed": seed, "learner": config["learner"]}
    samples = [index["sample_id"][i] for i in test]
    groups = [index["split_group_id"][i] for i in test]
    models = archive_predictions(seed, config, samples, labels[test], groups)
    target = DESTINATION / str(seed)
    target.mkdir(parents=True, exist_ok=True)
    for name in config["new_methods"]:
        marker = target / f"{name}.json"
        path = marker.with_suffix(".parquet")
        if marker.is_file():
            record = json.loads(marker.read_text())
            if record["identity"] != identity or file_digest(path) != record["prediction_sha256"]:
                raise ValueError(f"Invalid existing checkpoint: {marker}")
            predicted = pq.read_table(path, columns=["predicted"])["predicted"].to_numpy()
        else:
            matrix = matrices[name]
            model, params, trials = fit(matrix, labels, train, val, name, config, seed)
            probabilities = model.predict_proba(matrix[test])
            predicted = model.predict(matrix[test])
            if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1):
                raise ValueError(f"Invalid probabilities: {name}")
            partial = path.with_suffix(".partial")
            pq.write_table(pa.table({"sample_id": samples, "group": groups, "actual": labels[test],
                                     "predicted": predicted, "probability": probabilities.tolist()}), partial)
            partial.replace(path)
            record = {"identity": identity, "params": params, "trials": trials,
                      "features": matrix.shape[1], "metrics": metrics(labels[test], predicted, probabilities),
                      "prediction_sha256": file_digest(path), "prediction_path": str(path.relative_to(ROOT))}
            atomic_json(marker, record)
        models[name] = {**record, "predicted": predicted}
        print(f"seed={seed} method={name} macro_f1={record['metrics']['macro_f1']:.5f}", flush=True)
    contrasts = []
    for a, b in config["contrasts"]:
        first, second = models[a], models[b]
        report = bootstrap(seed, labels[test], first["predicted"], second["predicted"], groups)
        contrasts.append({"a": a, "b": b, **report,
                          "gain_nats_per_example": second["metrics"]["log_loss"] - first["metrics"]["log_loss"]})
    atomic_json(target / "complete.json", {"identity": identity, "pbs_job": os.getenv("PBS_JOBID"),
                "support": [len(train), len(val), len(test)], "contrasts": contrasts,
                "models": {name: {k: v for k, v in model.items() if k != "predicted"}
                           for name, model in models.items()}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    DESTINATION.mkdir(parents=True, exist_ok=True)
    lock = nullcontext() if args.benchmark else (DESTINATION / f"{args.seed}.lock").open("a")
    with lock as handle:
        if handle is not None:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.seed, args.benchmark)
