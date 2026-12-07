"""Paired code-only and known-prior prediction on frozen historical folds."""

import argparse
import os
import time
import warnings

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler

from common import (OUT, PLAN, ROOT, DATASET, finished, f1_from_confusion, index_and_folds,
                    resource_peak_mb, save_predictions)
from deltacode.extension_v1.design import matrices


def train_distribution(truth, key, train, validation, size, smoothings):
    n_keys = int(key.max()) + 1
    counts = np.bincount(key[train] * size + truth[train],
                         minlength=n_keys * size).reshape(n_keys, size)
    losses = []
    for alpha in smoothings:
        probability = (counts + alpha) / (counts.sum(axis=1, keepdims=True) + alpha * size)
        loss = -np.log(probability[key[validation], truth[validation]]).mean()
        losses.append(float(loss))
    alpha = smoothings[np.argmin(losses)]
    return counts, (counts + alpha) / (counts.sum(axis=1, keepdims=True) + alpha * size), alpha, losses


def baselines(folder, data):
    index, y, before, after, languages, language, train, validation, test = data
    zero = np.zeros_like(y)
    for setting, truth, size, named_keys in (
        ("code", y, 9, [("global", zero), ("language", language)]),
        ("known", after, 3, [("prior", before), ("prior_language", before * len(languages) + language)]),
    ):
        for arm, key in named_keys:
            counts, probability, alpha, losses = train_distribution(
                truth, key, train, validation, size, PLAN["smoothing_grid"])
            details = {"training_counts": counts.tolist(), "alpha": alpha,
                       "validation_log_loss_by_alpha": losses}
            if arm in ("global", "prior") and not finished(folder, setting, f"{arm}_majority"):
                save_predictions(folder, setting, f"{arm}_majority", test, index, before, y,
                                 truth, counts.argmax(axis=1)[key[test]], None, details)
            probability = probability[key[test]]
            if not finished(folder, setting, f"{arm}_probability"):
                save_predictions(folder, setting, f"{arm}_probability", test, index, before, y,
                                 truth, probability.argmax(axis=1), probability, details)


def scaled(matrix, train):
    if sparse.issparse(matrix):
        return matrix.tocsr()
    scaler = StandardScaler().fit(matrix[train])
    return scaler.transform(matrix).astype(np.float64, copy=False)


def join(*matrices):
    if any(sparse.issparse(matrix) for matrix in matrices):
        return sparse.hstack(matrices, format="csr", dtype=np.float64)
    return np.column_stack(matrices)


def model_objective(model, train, truth):
    log_probability = model.predict_log_proba(train)
    loss = -log_probability[np.arange(len(truth)), truth].mean()
    penalty = (model.coef_**2).sum() / (2 * model.C * len(truth))
    return float(loss + penalty)


def fit_path(matrix, truth, train, validation):
    train_matrix = matrix[train]
    validation_matrix = matrix[validation]
    y_train, y_val = truth[train], truth[validation]
    size = len(np.unique(y_train))
    config = PLAN["logistic"]
    fixed, stabilized, trials = [], [], []
    for c in config["C"]:
        model = LogisticRegression(C=c, solver=config["solver"], tol=config["tolerance"])
        for limit in config["iterations"]:
            model.set_params(max_iter=limit)
            start = time.monotonic()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(train_matrix, y_train)
            elapsed = time.monotonic() - start
            warning = any(issubclass(item.category, ConvergenceWarning) for item in caught)
            score = float(f1_from_confusion(confusion_matrix(y_val, model.predict(validation_matrix),
                                                            labels=np.arange(size))))
            trial = {"C": c, "limit": limit, "iterations": int(model.n_iter_.max()),
                     "converged": not warning, "objective": model_objective(model, train_matrix, y_train),
                     "validation_macro_f1": score, "wall_seconds": elapsed,
                     "process_peak_rss_mib": resource_peak_mb()}
            trials.append(trial)
            if limit == config["iterations"][0]:
                fixed.append((score, c, trial))
            if not warning or limit == config["iterations"][-1]:
                stabilized.append((score, model, trial))
                break
            # Each trial uses a cold start so the budget counts the reported iterations.
            model = LogisticRegression(C=c, solver=config["solver"], tol=config["tolerance"])
    _, chosen, info = max(stabilized, key=lambda trial: trial[0])
    return chosen, info, max(fixed, key=lambda trial: trial[0]), trials


def predict_arm(folder, data, setting, name, matrix, prepared=False):
    if finished(folder, setting, name):
        return
    index, y, before, after, languages, language, train, validation, test = data
    truth = y if setting == "code" else after
    matrix = matrix if prepared else scaled(matrix, train)
    prior = np.eye(3)[before]
    if setting == "known":
        matrix = join(matrix, prior)
    start = time.monotonic()
    model, selected, fixed, trials = fit_path(matrix, truth, train, validation)
    if not np.array_equal(model.classes_, np.arange(9 if setting == "code" else 3)):
        raise ValueError("Missing training class")
    probability = model.predict_proba(matrix[test])
    save_predictions(folder, setting, name, test, index, before, y, truth,
                     probability.argmax(axis=1), probability, {
                         "selected": selected, "trials": trials, "dimensions": matrix.shape[1],
                         "seconds": time.monotonic() - start, "pbs_job": os.getenv("PBS_JOBID"),
                     })
    if fixed[2] == selected:
        probability_fixed = probability
    else:
        config = PLAN["logistic"]
        fixed_model = LogisticRegression(C=fixed[1], solver=config["solver"], tol=config["tolerance"],
                                         max_iter=config["iterations"][0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            fixed_model.fit(matrix[train], truth[train])
        probability_fixed = fixed_model.predict_proba(matrix[test])
    save_predictions(folder, setting, f"{name}_fixed300", test, index, before, y, truth,
                     probability_fixed.argmax(axis=1), probability_fixed,
                     {"selected": fixed[2], "pbs_job": os.getenv("PBS_JOBID")})


def run(seed, stage):
    folder = OUT / "prediction" / str(seed)
    data = index_and_folds(seed)
    if stage == "baselines":
        baselines(folder, data)
        return
    if stage == "lexical":
        from lexical import run_lexical
        run_lexical(folder, data)
        return
    index, designs = matrices()
    if data[0]["sample_id"] != index["sample_id"]:
        raise ValueError("Static matrices disagree with evaluation rows")
    lengths = pq.read_table(DATASET, columns=["lengths"])["lengths"].combine_chunks().values.to_numpy()
    lengths = lengths.reshape(-1, 3)
    arms = {"length": lengths, "original": designs["legacy_full"],
            "relational": designs["legacy_relational"], "l5": designs["l5"],
            "control": designs["legacy_dependency"]}
    for setting in ("code", "known"):
        for name, matrix in arms.items():
            predict_arm(folder, data, setting, name, matrix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["baselines", "static", "lexical"])
    parser.add_argument("seed", type=int, choices=PLAN["seeds"])
    args = parser.parse_args()
    run(args.seed, args.stage)
