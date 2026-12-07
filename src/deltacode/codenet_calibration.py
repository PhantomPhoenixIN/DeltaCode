"""Multiclass calibration and validation-selected abstention on the frozen cohort."""
import csv
import json

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .codenet import SEEDS
from .codenet_cohort import OUT
from .codenet_confirm import CLASSES
from .pbs import atomic_json
from .quixbugs import write_csv


def calibration(y, probabilities):
    confidence = probabilities.max(axis=1)
    outcome = (probabilities.argmax(axis=1) == y)
    boundaries = np.minimum((confidence * 15).astype(int), 14)
    bins, ece = [], 0
    for bin_id in range(15):
        use = boundaries == bin_id
        count = int(use.sum())
        if not count:
            continue
        accuracy, mean_confidence = outcome[use].mean(), confidence[use].mean()
        ece += count / len(y) * abs(accuracy-mean_confidence)
        bins.append({"bin": bin_id, "n": count, "accuracy": accuracy, "confidence": mean_confidence})
    target = np.eye(len(CLASSES))[y]
    return {
        "log_loss": log_loss(y, probabilities, labels=range(len(CLASSES))),
        "brier_multiclass": np.square(probabilities-target).sum(axis=1).mean(),
        "ece_top_15": ece,
    }, bins


def threshold(y, prob):
    confidence = prob.max(axis=1)
    ranked = np.argsort(-confidence)
    score = confidence[ranked]
    wrong = (prob.argmax(axis=1)[ranked] != y[ranked]).cumsum()
    positions = np.flatnonzero(np.r_[score[:-1] != score[1:], True])
    acceptable = positions[wrong[positions] / (positions + 1) <= .2]
    return score[acceptable[-1]] if len(acceptable) else None


def run():
    root = OUT / "calibration"
    root.mkdir(exist_ok=True)
    table = pq.read_table(OUT / "cohort.parquet", columns=["sample_id", "label_value", "vector"])
    matrix = table["vector"].combine_chunks().values.to_numpy().reshape(-1, 180)
    labels = np.asarray([CLASSES.index(label) for label in table["label_value"].to_pylist()])
    metrics, bins, selective = [], [], []
    for seed in SEEDS:
        decisions = pq.read_table(OUT / str(seed) / "splits.parquet")
        if table["sample_id"].to_pylist() != decisions["sample_id"].to_pylist():
            raise ValueError("Calibration split identity mismatch")
        partition = decisions["partition"].to_numpy()
        train, validation, test = (np.flatnonzero(partition == x) for x in range(3))
        with (OUT / str(seed) / "metrics.csv").open() as stream:
            main = next(row for row in csv.DictReader(stream)
                        if row["protocol"] == "problem_disjoint" and row["method"] == "full")
        model = make_pipeline(StandardScaler(), LogisticRegression(C=float(main["C"]), max_iter=1200,
                                                                    class_weight="balanced"))
        model.fit(matrix[train], labels[train])
        val_logits, test_logits = (model.decision_function(matrix[indices]) for indices in (validation, test))
        optimum = minimize_scalar(
            lambda t: log_loss(labels[validation], softmax(val_logits/np.exp(t), axis=1),
                               labels=range(len(CLASSES))),
            bounds=(-2.302585, 2.302585), method="bounded")
        if not optimum.success:
            raise ValueError("Calibration optimizer failed")
        for name, temperature in (("uncalibrated", 1.), ("temperature", np.exp(optimum.x))):
            val_probs, probs = (softmax(logits/temperature, axis=1) for logits in (val_logits, test_logits))
            statistics, counts = calibration(labels[test], probs)
            metrics.append(dict(seed=seed, method=name, temperature=temperature, **statistics))
            bins.extend(dict(seed=seed, method=name, **row) for row in counts)
            cutoff = threshold(labels[validation], val_probs)
            eligible = probs.max(axis=1) >= cutoff if cutoff is not None else np.zeros(len(test), dtype=bool)
            mistakes = probs.argmax(axis=1) != labels[test]
            selective.append(dict(seed=seed, method=name, threshold=cutoff, coverage=eligible.mean(),
                                  assessed=int(eligible.sum()), test_size=len(test),
                                  error=mistakes[eligible].mean() if eligible.any() else None))
        print(f"calibrated seed={seed}", flush=True)
    write_csv(root / "calibration_results.csv", metrics)
    write_csv(root / "reliability.csv", bins)
    write_csv(root / "selective_prediction_results.csv", selective)
    atomic_json(root / "complete.json", {"seeds": SEEDS})


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
