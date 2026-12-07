"""Grouped generated-only APR evaluation under bug, project and tool shifts."""
from collections import defaultdict
import json

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .apr_sources import OUT
from .codenet import Groups, SEEDS
from .pbs import atomic_json
from .quixbugs import write_csv


def cohort(rows):
    graph = Groups()
    endpoints, seen = {}, {}
    for row in rows:
        bug = row["project"] + "/" + row["bug"]
        for endpoint in row["before_hashes"] + row["after_hashes"]:
            graph.union(bug, endpoints.setdefault(endpoint, bug))
        pair = tuple(sorted(zip(row["before_hashes"], row["after_hashes"])))
        inverse = tuple(sorted((after, before) for before, after in pair))
        key = min(pair, inverse)
        seen.setdefault(key, []).append(row)
    consistent = [min(items, key=lambda row: row["record"]) for items in seen.values()
                  if len({row["label"] for row in items}) == 1]
    groups = np.asarray([graph.find(row["project"] + "/" + row["bug"]) for row in consistent])
    return consistent, groups


def split(indices, groups, seed, size):
    left, right = next(GroupShuffleSplit(n_splits=1, test_size=size, random_state=seed)
                       .split(indices, groups=groups[indices]))
    return indices[left], indices[right]


def evaluate(rows, groups):
    features = np.asarray([row["vector"] for row in rows])
    length = np.asarray([[row["size"], row["files"]] for row in rows])
    labels = np.asarray([row["label"] == "CORRECT" for row in rows], dtype=int)
    values = np.arange(len(labels))
    methods = {"full": features, "signed": features[:, :45],
               "absolute": np.abs(features[:, :45]), "length": length}
    metrics, predictions = [], []

    def measure(seed, protocol, domain, train, val, test):
        if any(len(np.unique(labels[indices])) < 2 for indices in (train, val, test)):
            return
        assert not set(groups[train]) & set(groups[val])
        assert not (set(groups[train]) | set(groups[val])) & set(groups[test])
        for method, design in methods.items():
            fit = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
            fit.fit(design[train], labels[train])
            base = fit.predict_proba(design[test])[:, 1]
            validation = fit.predict_proba(design[val])[:, 1]
            adjusted = IsotonicRegression(out_of_bounds="clip").fit(validation, labels[val]).predict(base)
            for calibration, prob in (("none", base), ("isotonic", adjusted)):
                actual = labels[test]
                metrics.append(dict(seed=seed, protocol=protocol, domain=domain, method=method,
                                    calibration=calibration, train=len(train), validation=len(val),
                                    test=len(test), prevalence=actual.mean(),
                                    average_precision=average_precision_score(actual, prob),
                                    roc_auc=roc_auc_score(actual, prob), brier=brier_score_loss(actual, prob),
                                    log_loss=log_loss(actual, prob, labels=[0, 1])))
                predictions.extend(dict(seed=seed, protocol=protocol, domain=domain, method=method,
                                        calibration=calibration, sample_id=rows[i]["record"],
                                        group=groups[i], label=int(labels[i]), probability=float(p))
                                   for i, p in zip(test, prob))
    for seed in SEEDS:
        trainval, test = split(values, groups, seed, .2)
        train, validation = split(trainval, groups, seed+1, .25)
        measure(seed, "bug_disjoint", "all", train, validation, test)
        for field in ("project", "tool"):
            domains = defaultdict(list)
            for index, row in enumerate(rows):
                domains[row[field]].append(index)
            for domain, indexes in sorted(domains.items()):
                test = np.asarray(indexes)
                if len(test) < 20 or min(np.bincount(labels[test], minlength=2)) < 3:
                    continue
                others = values[~np.isin(groups, groups[test])]
                if len(set(groups[others])) < 4:
                    continue
                train, validation = split(others, groups, seed, .25)
                measure(seed, "leave_one_"+field+"_out", domain, train, validation, test)
    return metrics, predictions


def run():
    rows, groups = cohort(json.loads((OUT / "candidates.json").read_text()))
    if len(set(groups)) < 10 or len({row["label"] for row in rows}) != 2:
        raise ValueError("Generated-only cohort has insufficient independent groups or class support")
    metrics, predictions = evaluate(rows, groups)
    if not metrics:
        raise ValueError("No supported generated-only outcome comparisons")
    write_csv(OUT / "metrics.csv", metrics)
    write_csv(OUT / "predictions.csv", predictions)
    atomic_json(OUT / "evaluation.json", {"unique_rows": len(rows), "groups": len(set(groups)),
                                         "comparisons": len(metrics), "seeds": SEEDS})


if __name__ == "__main__":
    run()
