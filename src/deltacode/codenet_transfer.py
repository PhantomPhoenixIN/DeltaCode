"""Compare signed normalized counts with signed raw parser-node counts."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from importlib import import_module
from itertools import islice
import json
import os
import socket

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from tree_sitter import Language, Parser

from .codenet import SEEDS
from .codenet_confirm import CLASSES, bootstrap, metric
from .codenet_family import COHORT
from .pbs import ROOT, atomic_json, file_digest
from .representation import COMMENTS, FEATURES

OUT = COHORT / "transfer"
BATCH = 512


@lru_cache(maxsize=4)
def parser(language):
    return Parser(Language(import_module(f"tree_sitter_{language}").language()))


def raw_counts(source, language):
    tree = parser(language).parse(source.encode("utf-8"))
    if tree.root_node.has_error:
        raise ValueError(f"Unexpected parse failure for frozen {language} cohort")
    stack = [tree.root_node]
    counts = Counter()
    while stack:
        node = stack.pop()
        if node.type in COMMENTS:
            continue
        counts[f"{language}:{node.type}"] += 1
        stack.extend(node.children)
    return counts


def raw_delta(row):
    language = row["language_before"]
    delta = raw_counts(row["program_after"], language)
    delta.subtract(raw_counts(row["program_before"], language))
    return {key: value for key, value in delta.items() if value}


def cache_batch(job):
    directory, index, rows = job
    output = directory / f"{index:04d}.json"
    if not output.is_file():
        atomic_json(output, [raw_delta(row) for row in rows])
    return output


def learner(matrix, labels, train):
    return make_pipeline(
        StandardScaler(with_mean=False),
        LogisticRegression(C=1., max_iter=1200, class_weight="balanced"),
    ).fit(matrix[train], labels[train])


def run_seed(seed, design, raw, labels, languages, groups, ids, directory):
    path = COHORT / str(seed) / "splits.parquet"
    split = pq.read_table(path)
    if split["sample_id"].to_pylist() != ids or split["group"].to_pylist() != groups.tolist():
        raise ValueError(f"Seed {seed} split rows do not match the frozen cohort")
    output = directory / f"seed-{seed}-{file_digest(path)}.json"
    if output.is_file():
        return json.loads(output.read_text())
    assignments = split["partition"].to_numpy()
    if not np.isin(assignments, [0, 1, 2]).all():
        raise ValueError(f"Seed {seed} has invalid partitions")
    if sum(len(set(groups[assignments == part])) for part in range(3)) != len(set(groups)):
        raise ValueError(f"Seed {seed} has group leakage")
    results = []
    shared = [{key.split(":", 1)[1]: value for key, value in row.items()} for row in raw]
    with threadpool_limits(1):
        for held_out in ("all", *sorted(set(languages))):
            source = np.ones(len(labels), dtype=bool) if held_out == "all" else languages != held_out
            target = np.ones(len(labels), dtype=bool) if held_out == "all" else languages == held_out
            train = np.flatnonzero((assignments == 0) & source)
            test = np.flatnonzero((assignments == 2) & target)
            if len(set(labels[train])) != len(CLASSES) or not len(test):
                raise ValueError(f"Insufficient support for seed {seed} and {held_out}")
            vocabulary = DictVectorizer().fit(raw[index] for index in train)
            raw_matrix = vocabulary.transform(raw)
            shared_vocabulary = DictVectorizer().fit(shared[index] for index in train)
            shared_matrix = shared_vocabulary.transform(shared)
            predictions = {
                "raw_shared_spelling": learner(shared_matrix, labels, train).predict(shared_matrix[test]),
                "raw": learner(raw_matrix, labels, train).predict(raw_matrix[test]),
                "normalized": learner(design, labels, train).predict(design[test]),
            }
            results.append({
                "language": held_out, "train": len(train), "test": len(test),
                "test_classes": sorted(set(labels[test].tolist())),
                "raw_coordinates": len(vocabulary.feature_names_),
                "raw_shared_coordinates": len(shared_vocabulary.feature_names_),
                "raw_nonzero_test_rows": int(np.count_nonzero(raw_matrix[test].getnnz(axis=1))),
                "scores": {name: metric(labels[test], predicted) for name, predicted in predictions.items()},
                "contrast": bootstrap(seed, labels[test], predictions["normalized"], predictions["raw"], groups[test]),
                "shared_spelling_contrast": bootstrap(
                    seed, labels[test], predictions["normalized"], predictions["raw_shared_spelling"], groups[test]),
                "sample_ids": [ids[index] for index in test], "actual": labels[test].tolist(),
                "predictions": {name: value.tolist() for name, value in predictions.items()},
            })
            print(f"seed={seed} target={held_out} train={len(train)} test={len(test)}", flush=True)
    atomic_json(output, results)
    return results


def run():
    path = COHORT / "cohort.parquet"
    provenance = {
        "cohort_sha256": file_digest(path),
        "code_sha256": file_digest(ROOT / "src/deltacode/codenet_transfer.py"),
        "learner_sha256": file_digest(ROOT / "src/deltacode/codenet_confirm.py"),
    }
    directory = OUT / "-".join(value[:16] for value in provenance.values())
    directory.mkdir(parents=True, exist_ok=True)
    workers = int(os.getenv("DELTACODE_TRANSFER_WORKERS", "1"))
    print(f"host={socket.gethostname()} pbs={os.getenv('PBS_JOBID')} workers={workers} "
          f"seeds={SEEDS} input={path} output={directory} checkpoint=batch_and_seed", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parquet = pq.ParquetFile(path)
        batches = parquet.iter_batches(batch_size=BATCH, columns=[
            "language_before", "program_before", "program_after"])
        raw = []
        while chunk := list(islice(batches, workers)):
            start = len(raw) // BATCH
            jobs = [(directory, start + offset, batch.to_pylist()) for offset, batch in enumerate(chunk)]
            for cached in pool.map(cache_batch, jobs):
                raw.extend(json.loads(cached.read_text()))
            print(f"raw_rows={len(raw)}", flush=True)
    table = pq.read_table(path, columns=["sample_id", "split_group_id", "language_before", "label_value", "vector"])
    if len(raw) != len(table):
        raise ValueError("Raw feature count does not match canonical cohort")
    design = table["vector"].combine_chunks().values.to_numpy().reshape(-1, 4 * len(FEATURES))[:, :len(FEATURES)]
    labels = np.array([CLASSES.index(value) for value in table["label_value"].to_pylist()])
    ids = table["sample_id"].to_pylist()
    languages = np.array(table["language_before"].to_pylist())
    groups = np.array(table["split_group_id"].to_pylist())
    runs = [run_seed(seed, design, raw, labels, languages, groups, ids, directory) for seed in SEEDS]
    atomic_json(OUT / "evaluation.json", {
        "provenance": provenance,
        "scope": "frozen CodeNet v2, signed counts and fixed C=1",
        "runs": [{key: value for key, value in result.items()
                  if key not in ("sample_ids", "actual", "predictions")}
                 for run in runs for result in run],
    })


if __name__ == "__main__":
    run()
