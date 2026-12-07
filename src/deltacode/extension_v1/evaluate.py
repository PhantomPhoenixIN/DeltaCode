"""Validation-selected fixed-budget factorial with immutable grouped test folds."""
import argparse
import json
import os
from pathlib import Path
import time
import warnings

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             log_loss, matthews_corrcoef, precision_recall_fscore_support)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from deltacode.codenet_confirm import bootstrap, metric
from deltacode.pbs import atomic_json, file_digest
from .cohort import CLASSES, CONFIG, OUT, SEEDS, provenance, split_assignment
from .design import matrices

GRID = {
    "logistic": [{"C": .1}, {"C": 1.}],
    "histogram": [{"max_leaf_nodes": 15}, {"max_leaf_nodes": 31}],
    "extra_trees": [{"min_samples_leaf": 2}, {"min_samples_leaf": 10}],
    "mlp": [{"alpha": .0001}, {"alpha": .01}],
}


def learner(name, seed, params):
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, random_state=seed, **params))
    if name == "histogram":
        return HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=seed, **params)
    if name == "extra_trees":
        return ExtraTreesClassifier(n_estimators=96, random_state=seed, n_jobs=1, **params)
    return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,), max_iter=30,
                               random_state=seed, **params))


def fit_cell(X, y, train, validation, model_name, seed):
    best = None
    trials = []
    for params in GRID[model_name]:
        model = learner(model_name, seed, params)
        started = time.monotonic()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(X[train], y[train])
        score = metric(y[validation], model.predict(X[validation]))
        trials.append({"params": params, "validation_macro_f1": score, "fit_seconds": time.monotonic() - started,
                       "warnings": [str(item.message) for item in caught]})
        if best is None or score > best[0]:
            best = score, model, params
    return best[1], best[2], trials


def metrics(y, predicted, proba):
    classes = np.arange(len(CLASSES))
    p, r, f, support = precision_recall_fscore_support(y, predicted, labels=classes, zero_division=0)
    return {"macro_f1": metric(y, predicted), "accuracy": accuracy_score(y, predicted),
            "weighted_f1": f1_score(y, predicted, average="weighted"),
            "micro_f1": f1_score(y, predicted, average="micro"),
            "balanced_accuracy": balanced_accuracy_score(y, predicted),
            "mcc": matthews_corrcoef(y, predicted), "log_loss": log_loss(y, proba, labels=classes),
            "brier": float(np.mean(np.square(proba - (y[:, None] == classes)).sum(1))),
            "per_class": {label: {"precision": precision, "recall": recall, "f1": score, "support": int(n)}
                          for label, precision, recall, score, n in zip(CLASSES, p, r, f, support)},
            "confusion": confusion_matrix(y, predicted, labels=classes).tolist()}


def run(seed, model_name):
    config = json.loads(CONFIG.read_text())
    index, designs = matrices()
    partitions = split_assignment(index, seed)
    train, validation, test = (np.flatnonzero(partitions == part) for part in range(3))
    y = np.asarray([CLASSES.index(label) for label in index["label_value"]])
    if any(len(set(y[indices])) != len(CLASSES) for indices in (train, validation, test)):
        raise ValueError("Nine-class support gate failed")
    ids = np.asarray(index["sample_id"])[test]
    groups = np.asarray(index["split_group_id"])[test]
    language = np.asarray(index["language_before"])[test]
    output = OUT / "factorial" / str(seed) / model_name
    output.mkdir(parents=True, exist_ok=True)
    identity = {**provenance(), "seed": seed, "learner": model_name,
                "feature_receipt": file_digest(OUT / "static/complete.json"),
                "program": file_digest(Path(__file__))}
    records = {}
    heldout = {}
    for name in config["representations"]:
        path = output / f"{name}.parquet"
        marker = path.with_suffix(".json")
        if marker.is_file():
            saved = json.loads(marker.read_text())
            if saved["identity"] != identity:
                raise ValueError(f"Incompatible evaluation checkpoint {marker}")
            if path.is_file() and file_digest(path) == saved["prediction_sha256"]:
                records[name] = saved
                heldout[name] = pq.read_table(path, columns=["predicted"])["predicted"].to_numpy()
                continue
        X = designs[name]
        model, params, trials = fit_cell(X, y, train, validation, model_name, seed)
        predicted = model.predict(X[test])
        probability = model.predict_proba(X[test])
        if not np.isfinite(probability).all() or not np.allclose(probability.sum(1), 1):
            raise ValueError("Invalid held-out probabilities")
        temp = path.with_suffix(".partial")
        pq.write_table(pa.table({"sample_id": ids, "group": groups, "actual": y[test],
                                  "predicted": predicted, "language": language,
                                  "probability": probability.tolist()}), temp)
        temp.replace(path)
        saved = {"identity": identity, "model_revision": "local_fit", "pbs_job": os.getenv("PBS_JOBID"),
                 "selected": params, "trials": trials, "test": metrics(y[test], predicted, probability),
                 "prediction_sha256": file_digest(path), "features": X.shape[1]}
        atomic_json(marker, saved)
        records[name], heldout[name] = saved, predicted
        print(seed, model_name, name, saved["test"]["macro_f1"], flush=True)
    contrasts = []
    for a, b in config["contrasts"]:
        contrasts.append({"a": a, "b": b, **bootstrap(seed, y[test], heldout[a], heldout[b], groups),
                          "heldout_log_loss_reduction_nats": records[b]["test"]["log_loss"] - records[a]["test"]["log_loss"]})
    atomic_json(output / "complete.json", {"identity": identity, "rows": len(test),
                "cells": {name: row["prediction_sha256"] for name, row in records.items()}, "contrasts": contrasts})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("learner", choices=GRID)
    options = parser.parse_args()
    run(options.seed, options.learner)
