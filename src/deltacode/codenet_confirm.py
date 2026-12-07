"""Confirmatory grouped evaluation, directional inference, and LOLO-B."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .codenet import SEEDS
from .codenet_cohort import HASH_FIELDS, OUT
from .pbs import atomic_json
from .quixbugs import sha, write_csv
from .selection import CompactBasis

STATES = ("Accepted", "Compile Error", "Wrong Answer")
CLASSES = tuple(f"{a} -> {b}" for a in STATES for b in STATES)
METHODS = ("majority", "length", "signed", "absolute", "local", "compact", "full")


def partitions(seed, groups):
    assignments = {g: int(sha(f"{seed}:{g}")[:16], 16) % 10 for g in set(groups)}
    membership = np.array([assignments[g] for g in groups])
    return tuple(np.flatnonzero(mask) for mask in
                 (membership < 6, (membership >= 6) & (membership < 8), membership >= 8))


def train_model(method, X, y, train, validation):
    if method == "majority":
        model = DummyClassifier(strategy="prior").fit(X[train], y[train])
        return model, None
    best = None
    for strength in (.01, .1, 1., 10.):
        steps = [CompactBasis()] if method == "compact" else []
        model = make_pipeline(*steps, StandardScaler(),
                              LogisticRegression(C=strength, max_iter=1200, class_weight="balanced"))
        model.fit(X[train], y[train])
        score = metric(y[validation], model.predict(X[validation]))
        if best is None or score > best[0]:
            best = (score, model, strength)
    return best[1:]


def metric(actual, predicted):
    return f1_score(actual, predicted, labels=range(len(CLASSES)), average="macro", zero_division=0)


def bootstrap(seed, actual, signed, symmetric, groups):
    n = len(CLASSES)
    grouped, group_index = np.unique(groups, return_inverse=True)
    matrices = []
    for prediction in (signed, symmetric):
        flat = group_index * n * n + actual * n + prediction
        matrices.append(np.bincount(flat, minlength=len(grouped)*n*n).reshape(-1, n*n))
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(20):
        weights = rng.multinomial(len(grouped), np.full(len(grouped), 1 / len(grouped)), size=100)
        scores = []
        for matrix in matrices:
            counts = (weights @ matrix).reshape(-1, n, n)
            totals = counts.sum(1) + counts.sum(2)
            diagonal = np.diagonal(counts, axis1=1, axis2=2)
            scores.append(np.divide(2 * diagonal, totals, out=np.zeros_like(totals, dtype=float),
                                    where=totals > 0).mean(1))
        differences.extend(scores[0] - scores[1])
    lower, upper = np.quantile(differences, [.025, .975])
    return dict(seed=seed, test_groups=len(grouped), replicates=len(differences),
                delta_macro_f1=metric(actual, signed)-metric(actual, symmetric),
                lower_95=lower, upper_95=upper)


def run_seed(seed):
    output = OUT / str(seed)
    output.mkdir(exist_ok=True)
    manifest = output / "complete.json"
    expected = ("metrics.csv", "directional_bootstrap.csv", "predictions.parquet",
                "splits.parquet", "selection.csv")
    if manifest.exists() and all((output / path).is_file() for path in expected):
        return
    table = pq.read_table(OUT / "cohort.parquet", columns=[
        "sample_id", "split_group_id", "language_before", "label_value", "vector", "lengths",
        *HASH_FIELDS])
    groups = np.asarray(table["split_group_id"].to_pylist())
    ids = np.asarray(table["sample_id"].to_pylist())
    languages = np.asarray(table["language_before"].to_pylist())
    y = np.asarray([CLASSES.index(item) for item in table["label_value"].to_pylist()])
    X = table["vector"].combine_chunks().values.to_numpy().reshape(-1, 180)
    lengths = table["lengths"].combine_chunks().values.to_numpy().reshape(-1, 3)
    train, validation, test = partitions(seed, groups)
    splits = np.empty(len(y), dtype=np.int8)
    observed = {}
    for partition, indices in enumerate((train, validation, test)):
        if len(set(y[indices])) != len(CLASSES):
            raise ValueError(f"Seed {seed} partition {partition} lacks nine-class support")
        splits[indices] = partition
    for key in HASH_FIELDS:
        for value, partition in zip(table[key].to_pylist(), splits):
            if observed.setdefault(value, partition) != partition:
                raise ValueError(f"Endpoint leakage across partitions at seed {seed}")
    methods = {"majority": lengths, "length": lengths, "signed": X[:, :45],
               "absolute": np.abs(X[:, :45]), "local": X[:, 90:], "compact": X, "full": X}
    predictions, metrics = [], []
    contrasts = {}
    selected = []
    with threadpool_limits(1):
        for method in METHODS:
            design = methods[method]
            model, strength = train_model(method, design, y, train, validation)
            result = model.predict(design[test])
            proba = model.predict_proba(design[test])
            if method == "compact":
                selected = [dict(index=i, decision=decision, redundant_with=other)
                            for i, decision, other in model[0].audit_]
            metrics.append(dict(seed=seed, protocol="problem_disjoint", method=method, language="all",
                                train=len(train), validation=len(validation), test=len(test),
                                C=strength, macro_f1=metric(y[test], result)))
            contrasts[method] = result
            for offset, index in enumerate(test):
                predictions.append(dict(sample_id=ids[index], method=method, language=languages[index],
                                        actual=int(y[index]), predicted=int(result[offset]),
                                        probability=proba[offset].tolist(), group=groups[index]))
        for language in sorted(set(languages)):
            fit = train[languages[train] != language]
            tune = validation[languages[validation] != language]
            target = test[languages[test] == language]
            if not len(target) or len(set(y[fit])) < len(CLASSES) or not len(tune):
                continue
            for method in ("length", "signed", "absolute", "full"):
                design = methods[method]
                model, strength = train_model(method, design, y, fit, tune)
                result = model.predict(design[target])
                metrics.append(dict(seed=seed, protocol="lolo_b", method=method, language=language,
                                    train=len(fit), validation=len(tune), test=len(target),
                                    C=strength, macro_f1=metric(y[target], result)))
    write_csv(output / "metrics.csv", metrics)
    write_csv(output / "selection.csv", selected)
    write_csv(output / "directional_bootstrap.csv", [
        bootstrap(seed, y[test], contrasts["signed"], contrasts["absolute"], groups[test])
    ])
    for name, data in (("predictions", pa.Table.from_pylist(predictions)),
                       ("splits", pa.table({"sample_id": ids, "partition": splits, "group": groups}))):
        path = output / (name + ".partial")
        pq.write_table(data, path)
        path.replace(output / (name + ".parquet"))
    atomic_json(manifest, {"seed": seed, "predictions": len(predictions), "support": dict(Counter(y.tolist()))})
    print(f"seed={seed} complete", flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=min(len(SEEDS), int(os.getenv("OMP_NUM_THREADS", "1")))) as pool:
        list(pool.map(run_seed, SEEDS))
    atomic_json(OUT / "evaluation.json", {"seeds": SEEDS, "classes": CLASSES})
