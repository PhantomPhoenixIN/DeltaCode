"""Read immutable CodeNet inputs and write validated experiment records."""

import csv
import hashlib
import json
from pathlib import Path
import resource

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import confusion_matrix

from deltacode.extension_v1.cohort import CLASSES, DATASET, load_index, split_assignment
from deltacode.pbs import atomic_json, file_digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "results"
CONFIG = HERE / "protocol.json"
PLAN = json.loads(CONFIG.read_text())
STATES = tuple(CLASSES[i].split(" -> ")[1] for i in range(3))


def index_and_folds(seed, index=None):
    index = load_index() if index is None else index
    y = np.asarray([CLASSES.index(value) for value in index["label_value"]])
    before, after = np.divmod(y, len(STATES))
    languages, language = np.unique(index["language_before"], return_inverse=True)
    parts = split_assignment(index, seed)
    train, validation, test = (np.flatnonzero(parts == part) for part in range(3))
    return index, y, before, after, languages, language, train, validation, test


def f1_from_confusion(matrix):
    true_positive = np.diagonal(matrix, axis1=-2, axis2=-1)
    denominator = matrix.sum(axis=-2) + matrix.sum(axis=-1)
    scores = np.divide(2 * true_positive, denominator, where=denominator > 0,
                       out=np.zeros_like(denominator, dtype=float))
    return scores.mean(axis=-1)


def scores(actual, prediction, probability, size):
    matrix = confusion_matrix(actual, prediction, labels=np.arange(size))
    tp = matrix.diagonal()
    support = matrix.sum(axis=1)
    fp_tp = matrix.sum(axis=0)
    precision = np.divide(tp, fp_tp, where=fp_tp > 0, out=np.zeros(size))
    recall = np.divide(tp, support, where=support > 0, out=np.zeros(size))
    f1 = np.divide(2 * tp, support + fp_tp, where=(support + fp_tp) > 0, out=np.zeros(size))
    values = {
        "macro_f1": float(f1.mean()), "micro_f1": float(tp.sum() / len(actual)),
        "weighted_f1": float(f1 @ support / len(actual)),
        "accuracy": float(tp.sum() / len(actual)), "balanced_accuracy": float(recall[support > 0].mean()),
        "macro_f1_supported": float(f1[support > 0].mean()), "confusion": matrix.tolist(),
        "per_class": [{"precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
                      for p, r, f, n in zip(precision, recall, f1, support)],
    }
    if probability is not None:
        probability = np.asarray(probability, dtype=np.float64)
        if (probability.shape != (len(actual), size) or not np.isfinite(probability).all()
                or (probability < 0).any() or not np.allclose(probability.sum(axis=1), 1, atol=1e-9)):
            raise ValueError("Invalid probability matrix")
        truth = probability[np.arange(len(actual)), actual]
        values["log_loss"] = float(-np.log(np.maximum(truth, np.finfo(np.float64).eps)).mean())
        values["brier"] = float(np.mean((probability**2).sum(axis=1) - 2 * truth + 1))
    return values


def write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def resource_peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def save_predictions(folder, setting, name, test, index, before, y, truth, pred, prob, details):
    folder.mkdir(parents=True, exist_ok=True)
    size = 9 if setting == "code" else 3
    metrics = scores(truth[test], pred, prob, size)
    extra = {}
    if setting == "known":
        transition_prob = None
        if prob is not None:
            transition_prob = np.zeros((len(test), 9))
            transition_prob[np.arange(len(test))[:, None], before[test, None] * 3 + np.arange(3)] = prob
        extra["reconstructed_nine"] = scores(y[test], before[test] * 3 + pred, transition_prob, 9)
    path = folder / f"{setting}-{name}.parquet"
    temporary = path.with_suffix(".partial")
    pq.write_table(pa.table({
        "row": test, "sample_id": [index["sample_id"][i] for i in test],
        "group": [index["split_group_id"][i] for i in test], "previous": before[test],
        "actual": truth[test], "predicted": pred, "probability": None if prob is None else prob.tolist(),
    } if prob is not None else {
        "row": test, "sample_id": [index["sample_id"][i] for i in test],
        "group": [index["split_group_id"][i] for i in test],
        "previous": before[test], "actual": truth[test], "predicted": pred,
    }), temporary, compression="zstd")
    temporary.replace(path)
    atomic_json(path.with_suffix(".json"), {
        "setting": setting, "arm": name, "test": metrics, **extra, **details,
        "prediction_sha256": file_digest(path), "protocol_sha256": file_digest(CONFIG),
        "process_peak_rss_mib": resource_peak_mb(),
    })
    print(f"{folder.name} {setting} {name} F1={metrics['macro_f1']:.5f}", flush=True)


def finished(folder, setting, arm):
    path = folder / f"{setting}-{arm}.json"
    if not path.exists():
        return False
    record = json.loads(path.read_text())
    if (record["protocol_sha256"] != file_digest(CONFIG)
            or record["prediction_sha256"] != file_digest(path.with_suffix(".parquet"))):
        raise ValueError(f"Incompatible checkpoint {path}")
    return True
