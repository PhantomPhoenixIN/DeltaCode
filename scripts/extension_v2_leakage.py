"""Audit trajectory and author overlap on the frozen CodeNet v2 splits."""
from collections import Counter, defaultdict

import pyarrow.parquet as pq

from deltacode.extension_v1.cohort import DATASET, SEEDS, audit_edges, load_index, provenance, split_assignment
from deltacode.pbs import ROOT, atomic_json


def overlap(keys, assignment):
    masks = defaultdict(int)
    for key, split in zip(keys, assignment):
        if all(key):
            masks[key] |= 1 << int(split)
    return {"keys": len(masks), "cross_partition_keys": sum(mask.bit_count() > 1 for mask in masks.values()),
            "train_test_keys": sum((mask & 5) == 5 for mask in masks.values())}


def main():
    fields = ["sample_id", "author_group_id", "problem_id", "language_before", "language_after",
              "timestamp_before", "timestamp_after", "label_type", "pair_hash"]
    metadata = pq.read_table(DATASET, columns=fields).to_pydict()
    index = load_index()
    if metadata["sample_id"] != index["sample_id"]:
        raise ValueError("Cohort metadata order differs from the frozen index")
    authors = list(zip(metadata["author_group_id"]))
    author_problems = list(zip(metadata["author_group_id"], metadata["problem_id"]))
    trajectories = list(zip(metadata["author_group_id"], metadata["problem_id"], metadata["language_before"]))
    splits = {}
    for seed in SEEDS:
        assignment = split_assignment(index, seed)
        splits[str(seed)] = {"author": overlap(authors, assignment),
                             "author_problem": overlap(author_problems, assignment),
                             "author_problem_language": overlap(trajectories, assignment),
                             "problem": overlap(list(zip(metadata["problem_id"])), assignment)}
    endpoints = defaultdict(set)
    for language, before, after in zip(metadata["language_before"], index["source_hash_before"],
                                       index["source_hash_after"]):
        endpoints[before].add(language)
        endpoints[after].add(language)
    chronology = Counter()
    for before, after in zip(metadata["timestamp_before"], metadata["timestamp_after"]):
        if not before or not after:
            chronology["missing"] += 1
        else:
            chronology["ordered" if int(before) < int(after) else "tied" if before == after else "reversed"] += 1
    atomic_json(ROOT / "results/extension_v2/leakage_audit.json", {
        "identity": provenance(), "rows": len(metadata["sample_id"]),
        "recorded_clone_links_reconciled": audit_edges(index), "partitions": splits,
        "paired_language_mismatch": sum(a != b for a, b in zip(metadata["language_before"], metadata["language_after"])),
        "exact_endpoint_hashes_shared_across_languages": sum(len(languages) > 1 for languages in endpoints.values()),
        "unique_pair_hashes": len(set(metadata["pair_hash"])), "timestamps": dict(chronology),
        "outcome_types": dict(Counter(metadata["label_type"])),
        "scope": "Exact and normalized hash checks and documented clone links, plus metadata overlap. Unrecorded clone and pretraining contamination remain unresolved."})


if __name__ == "__main__":
    main()
