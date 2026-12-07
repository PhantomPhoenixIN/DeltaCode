"""Full-cohort H4 comparison on the frozen CodeNet v2 partitions."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
import socket
import sys

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from .codenet import SEEDS
from .codenet_confirm import CLASSES, bootstrap, metric, train_model
from .pbs import ROOT, atomic_json, file_digest
from .representation import FEATURES, KINDS

COHORT = ROOT / "results/codenet_confirmatory_v2"
OUT = COHORT / "family_ablation"
FEATURE_NAMES = tuple(f"{block}:{feature}" for block in ("signed", "relative", "old", "new")
                      for feature in FEATURES)


def feature_families():
    families = defaultdict(list)
    for index in range(len(FEATURE_NAMES)):
        feature = FEATURES[index % len(FEATURES)]
        if feature in KINDS:
            family = "syntax_structure"
        elif feature.endswith("_operator"):
            family = "contextual_operator"
        else:
            family = "operator_spelling"
        families[family].append(index)
    return dict(families)


def run_seed(seed, cohort_digest):
    splits_path = COHORT / str(seed) / "splits.parquet"
    provenance = {
        "seed": seed, "cohort_sha256": cohort_digest, "splits_sha256": file_digest(splits_path),
        "code_sha256": file_digest(ROOT / "src/deltacode/codenet_family.py"),
        "learner_sha256": file_digest(ROOT / "src/deltacode/codenet_confirm.py"),
        "extractor_sha256": file_digest(ROOT / "src/deltacode/representation.py"),
    }
    checkpoint = OUT / f"{seed}.json"
    if checkpoint.is_file():
        cached = json.loads(checkpoint.read_text())
        if cached["provenance"] == provenance:
            return cached
    table = pq.read_table(COHORT / "cohort.parquet",
                          columns=["sample_id", "split_group_id", "label_value", "vector"])
    split = pq.read_table(splits_path)
    if (split["sample_id"].to_pylist() != table["sample_id"].to_pylist()
            or split["group"].to_pylist() != table["split_group_id"].to_pylist()):
        raise ValueError(f"Seed {seed} split and cohort rows differ")
    partitions = split["partition"].to_numpy()
    train, validation, test = (np.flatnonzero(partitions == value) for value in range(3))
    labels = np.array([CLASSES.index(label) for label in table["label_value"].to_pylist()])
    groups = np.array(table["split_group_id"].to_pylist())
    if not np.isin(partitions, [0, 1, 2]).all() or any(
        len(set(labels[indices])) != len(CLASSES) for indices in (train, validation, test)
    ):
        raise ValueError(f"Seed {seed} has invalid partitions")
    if sum(len(set(groups[indices])) for indices in (train, validation, test)) != len(set(groups)):
        raise ValueError(f"Seed {seed} has group leakage")
    design = table["vector"].combine_chunks().values.to_numpy().reshape(-1, len(FEATURE_NAMES))
    families = feature_families()
    columns = np.arange(design.shape[1])
    variants = {
        "full": columns,
        **{f"only_{family}": indices for family, indices in families.items()},
        **{f"omit_{family}": np.setdiff1d(columns, indices) for family, indices in families.items()},
    }
    results, predictions = {}, {}
    with threadpool_limits(1):
        for name, indices in variants.items():
            matrix = design[:, indices]
            model, strength = train_model(name, matrix, labels, train, validation)
            validation_score = metric(labels[validation], model.predict(matrix[validation]))
            predictions[name] = model.predict(matrix[test])
            results[name] = {
                "C": strength, "coordinates": [FEATURE_NAMES[i] for i in indices],
                "validation_macro_f1": validation_score,
                "test_macro_f1": metric(labels[test], predictions[name]),
            }
            print(f"seed={seed} fit={name} coordinates={len(indices)}", flush=True)
        best = max(sorted(name for name in variants if name.startswith("only_")),
                   key=lambda name: results[name]["validation_macro_f1"])
        contrast = bootstrap(seed, labels[test], predictions["full"], predictions[best], groups[test])
    result = {
        "provenance": provenance, "selected_single_family": best, "models": results,
        "full_minus_selected_family": contrast,
        "test_predictions": {
            "sample_id": np.array(table["sample_id"].to_pylist())[test].tolist(),
            "actual": labels[test].tolist(),
            **{name: value.tolist() for name, value in predictions.items()},
        },
    }
    atomic_json(checkpoint, result)
    return result


def run():
    OUT.mkdir(exist_ok=True)
    digest = file_digest(COHORT / "cohort.parquet")
    workers = min(len(SEEDS), int(os.environ.get("DELTACODE_FAMILY_WORKERS", "1")))
    print(f"host={socket.gethostname()} python={sys.executable} numpy={np.__version__} "
          f"pbs={os.getenv('PBS_JOBID')} seeds={SEEDS} workers={workers} "
          f"input={COHORT} cohort_sha256={digest} output={OUT} checkpoint=per_seed", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        runs = list(pool.map(run_seed, SEEDS, [digest] * len(SEEDS)))
    atomic_json(OUT / "evaluation.json", {
        "scope": "prespecified H4 contrast with family partition documented after v2 evaluation",
        "contrasts": [
            {"selected_single_family": row["selected_single_family"],
             **row["full_minus_selected_family"]} for row in runs
        ],
        "mean_delta_descriptive": float(np.mean(
            [row["full_minus_selected_family"]["delta_macro_f1"] for row in runs])),
    })


if __name__ == "__main__":
    run()
