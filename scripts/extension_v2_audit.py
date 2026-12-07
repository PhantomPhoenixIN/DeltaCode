"""Reconstruct the legacy manuscript claims without altering historical outputs."""
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import f1_score

import extension_audit as legacy
from deltacode.pbs import ROOT, file_digest

AUDIT = ROOT / "audit"


def fixed_class_f1(actual, predicted):
    return float(f1_score(actual, predicted, labels=range(len(legacy.CLASSES)),
                          average="macro", zero_division=0))


def main():
    AUDIT.mkdir(exist_ok=True)
    legacy.OUT = AUDIT
    legacy.metric = fixed_class_f1
    legacy.main()
    receipt = AUDIT / "historical_audit.json"
    report = json.loads(receipt.read_text())
    raw_path = legacy.HISTORICAL / "efficiency/static.json"
    raw = json.loads(raw_path.read_text())["rows"]
    vector_type = pq.ParquetFile(legacy.DATASET).schema_arrow.field("vector").type
    bytes_per_vector = vector_type.list_size * (vector_type.value_type.bit_width // 8)
    assert all(item["bytes"] == bytes_per_vector for row in raw for item in row["measurements"])
    timing = median(median(item["ns"] for item in row["measurements"]) for row in raw) / 1e6
    assert np.isclose(timing, report["warm_static"]["median_ms"])
    claims = []
    for name, expected in (("full", .089), ("local", .088), ("absolute", .080),
                           ("signed", .074), ("majority", .068)):
        claims.append((f"{name} linear macro-F1", expected, report["static_macro_f1"][name], 3,
                       "results/codenet_confirmatory_v2/<seed>/predictions.parquet",
                       "Recomputed fixed-nine-class F1 from aligned held-out predictions"))
    claims.extend([
        ("Best historical encoder macro-F1", .128, report["frozen_macro_f1"][report["best_encoder"]], 3,
         "results/codenet_confirmatory_v2/<model>_<tokens>/<seed>.parquet",
         report["best_encoder"] + " is the retrospective maximum of the recorded means"),
        ("Histogram boosting macro-F1", .163, report["histogram_boosting_reported_mean"], 3,
         "results/codenet_confirmatory_v2/controls/<seed>.csv",
         "Recomputed mean from five saved fold metrics; no control predictions in this receipt"),
        ("Signed mixed-label collision rows", 76205, report["signed_collision"]["rows_in_mixed_groups"], 0,
         "results/codenet_confirmatory_v2/cohort.parquet", "Recomputed exact vector groups"),
        ("Signed empirical accuracy ceiling", .741, report["signed_collision"]["empirical_accuracy_ceiling"], 3,
         "results/codenet_confirmatory_v2/cohort.parquet", "Observed-cohort bound"),
        ("Static warm median ms", 3.18, timing, 2, str(raw_path.relative_to(ROOT)),
         "Median across 512 per-pair medians of three raw measurements"),
        ("Static float32 bytes per pair", 720, bytes_per_vector, 0,
         "results/codenet_confirmatory_v2/cohort.parquet",
         f"{vector_type.list_size} coordinates of {vector_type.value_type.bit_width} bits; event records excluded"),
        ("QuixBugs local minus edited-token MRR", .106, report["quixbugs"]["mrr_delta"], 3,
         "results/quixbugs/scores.csv", "Expected ranks under ties; average directions within each task"),
    ])
    with (AUDIT / "manuscript_result_verification.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("claim", "manuscript_approximation", "measured", "status", "source", "method"))
        for claim, target, observed, places, source, method in claims:
            status = "MATCH_AT_REPORTED_PRECISION" if round(observed, places) == target else "DISCREPANCY"
            writer.writerow((claim, target, observed, status, source, method))
    print(f"{len(claims)} claims checked; independent receipt SHA-256 {file_digest(receipt)}")


if __name__ == "__main__":
    main()
