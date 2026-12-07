"""Equal-output-dimension comparisons using frozen CodeNet v2 training groups."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
import time

import numpy as np
import pyarrow.parquet as pq
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .codenet import SEEDS
from .codenet_confirm import CLASSES, metric
from .codenet_family import COHORT
from .pbs import ROOT, atomic_json, file_digest
from .selection import CompactBasis

OUT = COHORT / "equal_dimension"
WIDTH = 45
METHODS = ("static_compact", "static_pca") + tuple(
    f"{name}_{length}" for name in ("codebert", "graphcodebert", "unixcoder", "codet5")
    for length in (256, 512)
)


def matrix_for(method, cohort):
    if method.startswith("static_"):
        return cohort["vector"].combine_chunks().values.to_numpy().reshape(len(cohort), -1)
    with np.load(COHORT / f"{method}.npz") as data:
        keys, embeddings = data["keys"], data["embeddings"]
    positions = []
    for side in ("before", "after"):
        wanted = np.array(cohort[f"source_hash_{side}"].to_pylist())
        index = np.searchsorted(keys, wanted)
        if (index >= len(keys)).any() or not np.array_equal(keys[index], wanted):
            raise ValueError(f"{method} is missing a source endpoint")
        positions.append(index)
    return embeddings[positions[1]] - embeddings[positions[0]]


def run_method(method, shared_identity):
    manifest = OUT / f"{method}.json"
    identity = {**shared_identity, "method": method}
    if not method.startswith("static_"):
        identity["embedding_sha256"] = file_digest(COHORT / f"{method}.npz")
    if manifest.is_file():
        cached = json.loads(manifest.read_text())
        if cached["identity"] == identity and len(cached["metrics"]) == len(SEEDS):
            return cached
    fields = ["sample_id", "label_value", "vector"] if method.startswith("static_") else [
        "sample_id", "label_value", "source_hash_before", "source_hash_after"]
    data = pq.read_table(COHORT / "cohort.parquet", columns=fields)
    labels = np.array([CLASSES.index(label) for label in data["label_value"].to_pylist()])
    ids = data["sample_id"].to_pylist()
    X = matrix_for(method, data)
    results = []
    with threadpool_limits(1):
        for seed in SEEDS:
            path = COHORT / str(seed) / "splits.parquet"
            split = pq.read_table(path)
            if split["sample_id"].to_pylist() != ids:
                raise ValueError(f"Seed {seed} split and cohort rows differ")
            membership = split["partition"].to_numpy()
            train, test = (np.flatnonzero(membership == part) for part in (0, 2))
            projection = CompactBasis(budget=WIDTH) if method == "static_compact" else PCA(
                n_components=WIDTH, svd_solver="randomized", random_state=seed)
            steps = [projection] if method == "static_compact" else [StandardScaler(), projection]
            model = make_pipeline(*steps, StandardScaler(),
                                  LogisticRegression(C=1., max_iter=1200, class_weight="balanced"))
            started = time.perf_counter()
            model.fit(X[train], labels[train])
            fit_seconds = time.perf_counter() - started
            if model[-1].n_features_in_ != WIDTH:
                raise ValueError(f"{method} seed {seed} lacks {WIDTH} eligible coordinates")
            pred = model.predict(X[test])
            results.append({
                "seed": seed, "test": len(test), "train": len(train), "width": WIDTH,
                "macro_f1": metric(labels[test], pred), "projection_and_fit_seconds": fit_seconds,
                "sample_ids": [ids[index] for index in test], "actual": labels[test].tolist(),
                "predicted": pred.tolist(),
            })
            print(f"method={method} seed={seed} test={len(test)} f1={results[-1]['macro_f1']:.5f}", flush=True)
    result = {"identity": identity, "metrics": results}
    atomic_json(manifest, result)
    return result


def run():
    OUT.mkdir(exist_ok=True)
    identity = {
        "cohort_sha256": file_digest(COHORT / "cohort.parquet"), "width": WIDTH,
        "code_sha256": file_digest(ROOT / "src/deltacode/codenet_equal_dimension.py"),
        "split_hashes": {str(seed): file_digest(COHORT / str(seed) / "splits.parquet") for seed in SEEDS},
    }
    workers = int(os.getenv("DELTACODE_DIMENSION_WORKERS", "1"))
    print(f"methods={METHODS} cohorts={identity} workers={workers}", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        runs = list(pool.map(run_method, METHODS, [identity] * len(METHODS)))
    atomic_json(OUT / "evaluation.json", {
        "scope": "training-only 45-dimensional projections; fixed learner; post-v2 sensitivity",
        "identity": identity,
        "methods": {method: [{k: v for k, v in row.items() if k not in ("sample_ids", "actual", "predicted")}
                             for row in run["metrics"]]
                    for method, run in zip(METHODS, runs, strict=True)},
    })
    print(f"RUN_STATUS=SUCCESS path={OUT / 'evaluation.json'}", flush=True)


if __name__ == "__main__":
    run()
