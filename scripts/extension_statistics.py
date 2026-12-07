"""Conditional paired intervals for the authored experiment's fixed predictions."""
from collections import defaultdict
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from deltacode.pbs import atomic_json, file_digest
from deltacode.extension_v1.cohort import OUT

behavior = OUT / "behavioral.json"
retrieval = OUT / "authored_retrieval.json"
fixture_rows = json.loads(behavior.read_text())["rows"]
queries = json.loads(retrieval.read_text())["per_query"]

grouped = defaultdict(list)
for row in fixture_rows:
    grouped[row["template"]].append(row)
templates = sorted(grouped)
labels = np.array([grouped[template][0]["changed"] for template in templates])
inputs = defaultdict(list)
for row in queries:
    inputs[(row["template"], row["method"])].append(row["mrr"])

rng = np.random.default_rng(42)
draws = rng.integers(0, len(templates), size=(10000, len(templates)))
boot = []
metrics = {}
for a, b in (("relational", "legacy"), ("dependency", "relational")):
    predictions = [np.array([np.mean([row["prediction"][method] for row in grouped[template]])
                             for template in templates]) for method in (a, b)]
    differences = np.array([np.mean(inputs[(template, a)]) - np.mean(inputs[(template, b)])
                            for template in templates])
    boot = [roc_auc_score(labels[draw], predictions[0][draw]) -
            roc_auc_score(labels[draw], predictions[1][draw]) for draw in draws
            if len(set(labels[draw])) == 2]
    metrics[f"{a}_minus_{b}"] = {
        "mrr_difference": float(differences.mean()),
        "mrr_interval_95": np.quantile(differences[draws].mean(axis=1), [.025, .975]).tolist(),
        "auc_difference": roc_auc_score(labels, predictions[0]) - roc_auc_score(labels, predictions[1]),
        "auc_interval_95": np.quantile(boot, [.025, .975]).tolist(),
        "auc_eligible_draws": len(boot)}
atomic_json(OUT / "authored_statistics.json", {"results": metrics, "templates": len(templates),
    "positive_templates": int(labels.sum()), "bootstrap_draws": len(draws), "seed": 42,
    "scope": "exploratory conditional intervals with fixed indices and fitted template holdout predictions",
    "behavior_sha256": file_digest(behavior), "retrieval_sha256": file_digest(retrieval)})
