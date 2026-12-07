"""Read and audit the immutable historical cohort and split manifests."""
import csv
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from deltacode.codenet_confirm import CLASSES
from deltacode.codenet_cohort import HASH_FIELDS
from deltacode.pbs import ROOT, file_digest

HISTORICAL = ROOT / "results/codenet_confirmatory_v2"
DATASET = HISTORICAL / "cohort.parquet"
OUT = ROOT / "results/extension_v1"
CONFIG = ROOT / "configs/extension_v1/protocol.json"
SEEDS = (42, 123, 2026, 3407, 7777)
SPLIT_FILES = {seed: HISTORICAL / str(seed) / "splits.parquet" for seed in SEEDS}


def load_index():
    return pq.read_table(DATASET, columns=["sample_id", "language_before", "label_value",
                                          "split_group_id", *HASH_FIELDS]).to_pydict()


def split_assignment(index, seed):
    ids = index["sample_id"]
    groups = index["split_group_id"]
    splits = pq.read_table(SPLIT_FILES[seed]).to_pydict()
    mapping = dict(zip(splits["sample_id"], zip(splits["group"], splits["partition"])))
    if len(mapping) != len(ids) or len(splits["sample_id"]) != len(ids) or mapping.keys() != set(ids):
        raise ValueError(f"Seed {seed} split and cohort ID sets differ")
    partitions = []
    observed = {}
    for sample, group in zip(ids, groups):
        recorded_group, part = mapping[sample]
        if recorded_group != group or part not in (0, 1, 2) or observed.setdefault(group, part) != part:
            raise ValueError(f"Seed {seed} group or partition mismatch")
        partitions.append(part)
    for field in HASH_FIELDS:
        endpoints = {}
        # Share the dictionary across sides within each hash namespace below.
        other = field.replace("_before", "_after")
        if other == field:
            continue
        for key in (field, other):
            for value, part in zip(index[key], partitions):
                if endpoints.setdefault(value, part) != part:
                    raise ValueError(f"Seed {seed} endpoint overlap in {key}")
    return np.asarray(partitions, dtype=np.int8)


def audit_edges(index):
    original = ROOT / "results/codenet_confirmatory"
    old = pq.read_table(original / "cohort.parquet", columns=["sample_id", "split_group_id"]).to_pydict()
    old_group = dict(zip(old["sample_id"], old["split_group_id"]))
    remap = {}
    for sample, group in zip(index["sample_id"], index["split_group_id"]):
        previous = old_group[sample]
        if remap.setdefault(previous, group) != group:
            raise ValueError("Original grouping was split")
    count = 0
    with (original / "duplicate_audit/candidates.csv").open() as file:
        for row in csv.DictReader(file):
            if remap[row["group"]] != remap[row["other_group"]]:
                raise ValueError("Documented clone edge crosses revised group")
            count += 1
    return count


def provenance():
    return {"dataset_sha256": file_digest(DATASET), "split_sha256": {
        str(seed): file_digest(path) for seed, path in SPLIT_FILES.items()},
        "config_sha256": file_digest(CONFIG), "classes": list(CLASSES)}
