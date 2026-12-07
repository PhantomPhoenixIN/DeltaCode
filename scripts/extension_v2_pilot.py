"""Run the frozen training/validation smoke pilot on saved CodeNet features."""
import json
from pathlib import Path
import time
import warnings

import numpy as np
import pyarrow.parquet as pq
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss

from deltacode.extension_v1.cohort import CLASSES, DATASET, OUT, SPLIT_FILES, load_index, split_assignment
from deltacode.extension_v1.collisions import group_rows, refinement, summarize
from deltacode.pbs import ROOT, atomic_json, file_digest

CONFIG = ROOT / "configs/extension_v2/stage_c_direction_pilot.json"


def sample_partition(index, partition, assignment, per_class, rng):
    rows = np.flatnonzero(assignment == partition)
    labels = np.array([CLASSES.index(index["label_value"][row]) for row in rows])
    chosen = np.sort(np.concatenate([rng.choice(rows[labels == label], per_class, replace=False)
                                    for label in range(len(CLASSES))]))
    return chosen


def feature_rows(index, selected):
    marker = OUT / "static/complete.json"
    receipt = json.loads(marker.read_text())
    if receipt["rows"] != len(index["sample_id"]) or receipt["identity"]["dataset_sha256"] != file_digest(DATASET):
        raise ValueError("Static cache receipt does not match CodeNet")
    legacy = pq.read_table(DATASET, columns=["vector"])["vector"].combine_chunks()
    full = legacy.values.to_numpy().reshape(len(index["sample_id"]), -1)[selected]
    role_blocks = []
    offset = 0
    for shard in receipt["shards"]:
        end = offset + shard["rows"]
        rows = selected[(selected >= offset) & (selected < end)]
        if len(rows):
            path = marker.parent / shard["path"]
            if file_digest(path) != shard["sha256"]:
                raise ValueError(f"Invalid feature shard {path}")
            with np.load(path, allow_pickle=False) as data:
                local = rows - offset
                if data["sample_id"][local].tolist() != [index["sample_id"][row] for row in rows]:
                    raise ValueError(f"Misaligned feature shard {path}")
                if not data["available"][local].all():
                    raise ValueError(f"Unavailable features in {path}")
                role_blocks.append(data["relational"][local])
        offset = end
    if offset != receipt["rows"] or sum(map(len, role_blocks)) != len(selected):
        raise ValueError("Incomplete feature receipt coverage")
    return full, np.concatenate(role_blocks), file_digest(marker)


def main():
    config = json.loads(CONFIG.read_text())
    seed = config["split_seed"]
    rng = np.random.default_rng(config["sample_seed"])
    index = load_index()
    assignment = split_assignment(index, seed)
    train, val = (sample_partition(index, config["partitions"][name], assignment,
                                   config[f"{name}_rows_per_class"], rng)
                  for name in ("train", "validation"))
    selected = np.sort(np.concatenate((train, val)))
    if np.any(assignment[selected] == 2):
        raise ValueError("Test rows entered pilot")
    fit, evaluate = np.searchsorted(selected, train), np.searchsorted(selected, val)
    labels = np.array([CLASSES.index(index["label_value"][row]) for row in selected])
    full, roles, static_sha = feature_rows(index, selected)
    signed = full[:, :45]
    variants = {"signed": signed, "absolute": np.abs(signed), "legacy_full": full,
                "legacy_relational": np.column_stack((full, roles)),
                "legacy_full_noise": np.column_stack((full, rng.normal(size=roles.shape).astype(np.float32)))}
    groupings = {}
    results = {}
    predictions = {}
    for name in config["representations"]:
        matrix = variants[name]
        model = LogisticRegression(C=config["learner"]["C"], max_iter=config["learner"]["max_iter"])
        start = time.monotonic()
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(matrix[fit], labels[fit])
        p = model.predict_proba(matrix[evaluate])
        if not np.isfinite(p).all():
            raise ValueError(f"Nonfinite probabilities in {name}")
        groups = group_rows(matrix[evaluate])
        groupings[name] = groups
        results[name] = {"dimensions": matrix.shape[1], "fit_predict_seconds": time.monotonic() - start,
                         "macro_f1": f1_score(labels[evaluate], p.argmax(1), average="macro", zero_division=0),
                         "log_loss": log_loss(labels[evaluate], p, labels=range(len(CLASSES))),
                         "convergence_warnings": sum(issubclass(w.category, ConvergenceWarning) for w in recorded),
                         "collision": summarize(groups, labels[evaluate], len(CLASSES))}
        predictions[name] = p.tolist()
    for name in ("legacy_relational", "legacy_full_noise"):
        refinement(groupings["legacy_full"], groupings[name])
        if results[name]["collision"]["empirical_entropy_bits"] > results["legacy_full"]["collision"]["empirical_entropy_bits"] + 1e-12:
            raise ValueError(f"Entropy increased after nested refinement in {name}")
    path = ROOT / "results/extension_v2/stage_c_direction_pilot"
    path.mkdir(parents=True, exist_ok=True)
    atomic_json(path / "predictions.json", {"ids": [index["sample_id"][i] for i in val],
                                            "classes": list(CLASSES),
                                            "actual": labels[evaluate].tolist(), "probabilities": predictions})
    atomic_json(path / "complete.json", {"config_sha256": file_digest(CONFIG),
                "program_sha256": file_digest(Path(__file__)), "cohort_sha256": file_digest(DATASET),
                "split_sha256": file_digest(SPLIT_FILES[seed]), "feature_receipt_sha256": static_sha,
                "predictions_sha256": file_digest(path / "predictions.json"),
                "train_ids": [index["sample_id"][i] for i in train],
                "validation_rows": len(val), "test_rows": 0, "results": results})
    print(path / "complete.json")


if __name__ == "__main__":
    main()
