"""Finite-cohort label ambiguity and exact partition refinement diagnostics."""

from math import log
import time

import numpy as np
import pyarrow.parquet as pq

from common import DATASET, OUT, PLAN, write_table
from deltacode.extension_v1.collisions import group_rows
from deltacode.extension_v1.design import matrices
from deltacode.extension_v1.cohort import CLASSES
from deltacode.pbs import atomic_json, file_digest


def describe(groups, outcome):
    width = int(outcome.max()) + 1
    counts = np.bincount(groups * width + outcome,
                         minlength=(int(groups.max()) + 1) * width).reshape(-1, width)
    sizes = counts.sum(axis=1)
    mixed = (counts > 0).sum(axis=1) > 1
    repeat_sizes = sizes[sizes > 1]
    a, b = np.nonzero(counts)
    weights = counts[a, b]
    ceiling = counts.max(axis=1).sum() / len(outcome)
    return {
        "rows": len(outcome), "unique": len(sizes),
        "singleton_vector_fraction": float((sizes == 1).mean()),
        "singleton_row_fraction": float((sizes == 1).sum() / len(outcome)),
        "mixed_groups": int(mixed.sum()), "mixed_rows": int(sizes[mixed].sum()),
        "mixed_row_fraction": float(sizes[mixed].sum() / len(outcome)),
        "error_floor": float(1 - ceiling), "accuracy_ceiling": float(ceiling),
        "opposite_label_pairs": int(((sizes**2 - (counts**2).sum(axis=1)) // 2).sum()),
        "entropy_nats": float(weights @ np.log(sizes[a] / weights) / len(outcome)),
        "median_collision_size": float(np.median(repeat_sizes)) if len(repeat_sizes) else None,
        "p95_collision_size": float(np.quantile(repeat_sizes, .95)) if len(repeat_sizes) else None,
    }


def refine(*keys):
    return np.unique(np.column_stack(keys), axis=0, return_inverse=True)[1]


def main():
    started = time.monotonic()
    index, features = matrices()
    y = np.array([CLASSES.index(value) for value in index["label_value"]])
    before, after = divmod(y, 3)
    language_names, language = np.unique(index["language_before"], return_inverse=True)
    context = refine(before, language)
    rows = []
    base_entropy = describe(context, after)["entropy_nats"]
    for name, group in (("none", np.zeros_like(y)), ("prior", before), ("prior_language", context)):
        rows.append({"representation": name, "context": "as_named", "outcome": "after",
                     **describe(group, after), "delta_vs_prior_language_nats": None})
    length = pq.read_table(DATASET, columns=["lengths"])["lengths"].combine_chunks().values.to_numpy()
    original = features["legacy_full"]
    rng = np.random.default_rng(PLAN["noise_seed"])
    projection = rng.normal(size=(original.shape[1], 32)).astype(np.float32) / np.sqrt(32)
    keys = {
        "original_plus_noise": refine(group_rows(original), group_rows(rng.standard_normal((len(y), 20), dtype=np.float32))),
        "unique_row_diagnostic": np.arange(len(y)),
        "source_hash_diagnostic": refine(np.asarray(index["source_hash_before"]), np.asarray(index["source_hash_after"])),
        "coarse_original": group_rows(np.sign(original)),
        "length": group_rows(length.reshape(-1, 3)),
        "original_projection32": group_rows(original @ projection),
    }
    for name, matrix in features.items():
        keys[name] = group_rows(matrix)
    keys["signed_positive_negative"] = group_rows(
        np.column_stack((np.maximum(features["signed"], 0), np.maximum(-features["signed"], 0))))
    if not np.array_equal(refine(keys["signed"], keys["signed_positive_negative"]).shape, keys["signed"].shape):
        raise AssertionError("Unexpected directional key shape")
    if len(np.unique(keys["signed"])) != len(np.unique(keys["signed_positive_negative"])):
        raise AssertionError("Invertible recoding changed the exact partition")
    for name, group in keys.items():
        for label, current in (("none", group), ("prior", refine(group, before)),
                               ("prior_language", refine(group, context))):
            value = describe(current, after)
            rows.append({"representation": name, "context": label, "outcome": "after", **value,
                         "delta_vs_prior_language_nats": base_entropy - value["entropy_nats"]
                         if label == "prior_language" else None})
        rows.append({"representation": name, "context": "none", "outcome": "transition",
                     **describe(group, y), "delta_vs_prior_language_nats": None})
    write_table(OUT / "conditional_information.csv", rows)

    dependency = features["legacy_dependency"][:, -5:]
    labels = ("python_proxy_available", "return_argument_set_change", "return_argument_count_delta",
              "control_node_delta", "max_control_depth_delta")
    cohort = np.arange(len(y))
    coverage = []
    for strata, values, display in (
        ("all", np.zeros(len(y), dtype=int), ["all"]),
        ("language", language, language_names),
        ("transition", y, CLASSES),
        ("token_edit_cost", np.digitize(features["l0"][:, 3], [5, 17]), ("0-4", "5-16", "17+")),
    ):
        for group, label in enumerate(display):
            selection = values == group
            for j, feature in enumerate(labels):
                available = selection & (dependency[:, 0] > 0) if j in (1, 2) else selection
                observed = dependency[available, j]
                coverage.append({"stratum": strata, "value": label, "feature": feature,
                                 "rows": int(selection.sum()), "available": int(available.sum()),
                                 "unavailable": int(selection.sum() - available.sum()),
                                 "nonzero": int(np.count_nonzero(observed)),
                                 "variance": float(np.var(observed)) if len(observed) else None})
    write_table(OUT / "dependency_coverage.csv", coverage)
    atomic_json(OUT / "information_complete.json", {
        "elapsed_seconds": time.monotonic() - started, "rows": len(y),
        "cohort_sha256": file_digest(DATASET),
        "conditional_information_sha256": file_digest(OUT / "conditional_information.csv"),
        "dependency_coverage_sha256": file_digest(OUT / "dependency_coverage.csv"),
    })


if __name__ == "__main__":
    main()
