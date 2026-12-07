"""Recompute manuscript claims from historical artifacts without writing to them."""
from collections import Counter, defaultdict
import csv
import json
import statistics

import numpy as np
import pyarrow.parquet as pq

from deltacode.codenet_confirm import metric
from deltacode.pbs import ROOT, atomic_json, read_plan, receipt_valid
from deltacode.extension_v1.cohort import CLASSES, DATASET, HISTORICAL, OUT, SEEDS, audit_edges, load_index, provenance, split_assignment
from deltacode.extension_v1.collisions import group_rows, summarize

RESULT = ROOT / "results"


def read_json(relative):
    return json.loads((RESULT / relative).read_text())


def records(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def retrieval():
    buckets = defaultdict(list)
    for row in records(RESULT / "quixbugs/scores.csv"):
        buckets[(row["query"], row["method"])].append((float(row["similarity"]), row["relevant"] == "True"))
    task = defaultdict(lambda: defaultdict(list))
    for (query, method), entries in buckets.items():
        if len(entries) != 40:
            raise ValueError("Unexpected QuixBugs index size")
        relevant, = (score for score, flag in entries if flag)
        lo = 1 + sum(score > relevant for score, _ in entries)
        hi = sum(score >= relevant for score, _ in entries)
        task[query.split("/")[1]][method].append(statistics.mean(1 / rank for rank in range(lo, hi+1)))
    delta = [statistics.mean(values["local"]) - statistics.mean(values["edited_tokens"])
             for values in task.values()]
    estimate = np.quantile(np.random.default_rng(42).choice(delta, (2000, len(delta))).mean(axis=1), [.025, .975])
    previous = records(RESULT / "quixbugs/paired_bootstrap.csv")[0]
    matches = np.allclose([statistics.mean(delta), *estimate], [float(previous[key]) for key in
                          ("delta_mrr", "lower_95", "upper_95")])
    if not matches:
        raise ValueError("Retrieval reproduction differs from stored estimate")
    return {"tasks": len(task), "mrr_delta": statistics.mean(delta), "interval_95": estimate.tolist()}


def reconstruct(path, expected):
    rows = pq.read_table(path, columns=["sample_id", "actual", "predicted", "method", "group"]).to_pydict()
    methods = defaultdict(lambda: (set(), [], []))
    for sample, y, pred, method, group in zip(*(rows[k] for k in ("sample_id", "actual", "predicted", "method", "group"))):
        ids, actual, predicted = methods[method]
        if expected.get(sample) != (y, group) or sample in ids:
            raise ValueError(f"Mismatched historical predictions {path}")
        ids.add(sample)
        actual.append(y)
        predicted.append(pred)
    if any(ids != expected.keys() for ids, _, _ in methods.values()):
        raise ValueError(f"Incomplete historical prediction coverage {path}")
    return {name: metric(actual, predicted) for name, (_, actual, predicted) in methods.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    index = load_index()
    labels = np.array([CLASSES.index(label) for label in index["label_value"]])
    vector = pq.read_table(DATASET, columns=["vector"])["vector"].combine_chunks().values.to_numpy().reshape(-1, 180)
    collision = summarize(group_rows(vector[:, :45]), labels, len(CLASSES))
    original = next(row for row in records(HISTORICAL / "collisions/representation_collisions.csv")
                    if row["language"] == "all" and row["form"] == "signed")
    if (collision["mixed_groups"] != int(original["mixed_groups"])
        or collision["rows_in_mixed_groups"] != int(original["rows_in_mixed_groups"])
        or not np.isclose(collision["empirical_accuracy_ceiling"], float(original["empirical_accuracy_bound"]))):
        raise ValueError("Historical collision mismatch")
    static = defaultdict(list)
    neural = defaultdict(list)
    support = {}
    for seed in SEEDS:
        partition = split_assignment(index, seed)
        support[str(seed)] = np.bincount(partition, minlength=3).tolist()
        expected = {index["sample_id"][i]: (labels[i], index["split_group_id"][i]) for i in np.flatnonzero(partition == 2)}
        for name, value in reconstruct(HISTORICAL / str(seed) / "predictions.parquet", expected).items():
            static[name].append(value)
        for model in ("codebert", "graphcodebert", "codet5", "unixcoder"):
            for length in (256, 512):
                for name, value in reconstruct(HISTORICAL / f"{model}_{length}" / f"{seed}.parquet", expected).items():
                    neural[f"{model}_{length}:{name}"].append(value)
    means = {name: statistics.mean(values) for name, values in neural.items()}
    histogram = [float(row["macro_f1"]) for seed in SEEDS for row in
                 records(HISTORICAL / "controls" / f"{seed}.csv")
                 if row["condition"] == "histogram_boosting" and row["status"] == "COMPLETED"]
    if len(histogram) != len(SEEDS):
        raise ValueError("Missing histogram boosting rows")
    plans = read_plan(ROOT / "configs/experiments/confirmatory_v2.json")
    verified = [name for name, stage in plans.items() if receipt_valid(stage)]
    if len(verified) != len(plans):
        raise ValueError(f"Verified only {len(verified)}/{len(plans)} v2 historical receipts")
    efficiency = next(row for row in read_json("codenet_confirmatory_v2/efficiency/evaluation.json")["summaries"]
                      if row["method"] == "static" and row["language"] == "all")
    behavior = read_json("behavioral_probe/executable_evaluation.json")
    annotation = read_json("annotation_audit/local_evaluation.json")["overall"]
    atomic_json(OUT / "historical_audit.json", {
        "provenance": provenance(), "cohort": {"rows": len(labels),
            "groups": len(set(index["split_group_id"])), "near_clone_links_reconciled": audit_edges(index),
            "labels": dict(Counter(index["label_value"])), "languages": dict(Counter(index["language_before"])),
            "splits_train_validation_test": support, "invalidated": "CodeNet v1"},
        "quixbugs": retrieval(), "static_macro_f1": {key: statistics.mean(values) for key, values in static.items()},
        "frozen_macro_f1": means, "best_encoder": max(means, key=means.get),
        "histogram_boosting_reported_mean": statistics.mean(histogram), "signed_collision": collision,
        "warm_static": efficiency, "behavior": {key: behavior[key] for key in ("case_groups", "inputs_per_case_side", "roc_auc")},
        "synthetic_oracle": read_json("annotation_audit/synthetic_oracle.json")["summary"]["all"],
        "natural_model_audit": annotation, "generated_apr_unique": read_json("apr_confirmatory/evaluation.json")["unique_rows"],
        "swe_unique": read_json("swe_lomo_recovery/evaluation.json")["unique"], "verified_dispatch_stages": verified})


if __name__ == "__main__":
    main()
