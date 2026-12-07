"""Audit constraint feasibility and evaluate leakage-sensitive partitions."""

from collections import defaultdict
import time

import numpy as np
import pyarrow.parquet as pq
from sklearn.model_selection import GroupShuffleSplit

from common import DATASET, OUT, PLAN, index_and_folds, write_table
from deltacode.codenet import Groups
from deltacode.extension_v1.cohort import CLASSES, audit_edges
from deltacode.extension_v1.design import matrices
from deltacode.pbs import atomic_json
from prediction import predict_arm


def split_keys(keys, seed):
    rows = np.arange(len(keys))
    train, rest = next(GroupShuffleSplit(n_splits=1, test_size=.4, random_state=seed).split(rows, groups=keys))
    val, test = next(GroupShuffleSplit(n_splits=1, test_size=.5, random_state=seed+1).split(rest, groups=keys[rest]))
    result = np.empty(len(keys), dtype=np.int8)
    result[train], result[rest[val]], result[rest[test]] = 0, 1, 2
    return result


def intersection_counts(before, after, part):
    result = {}
    own = [[set(x[part == split]) for split in range(3)] for x in (before, after)]
    for a, b in ((0,1),(0,2),(1,2)):
        result[f"{a}-{b}"] = {"before_before": len(own[0][a] & own[0][b]),
                              "after_after": len(own[1][a] & own[1][b]),
                              "before_after": len(own[0][a] & own[1][b]),
                              "after_before": len(own[1][a] & own[0][b])}
    return result


def overlap(values, assignments):
    sets = [set(values[assignments == part]) for part in range(3)]
    return len((sets[0] & sets[1]) | (sets[0] & sets[2]) | (sets[1] & sets[2]))


def main():
    started = time.monotonic()
    metadata = pq.read_table(DATASET, columns=["sample_id", "problem_id", "author_group_id", "pair_hash"]).to_pydict()
    index, features = matrices()
    if metadata["sample_id"] != index["sample_id"]:
        raise ValueError("Metadata order mismatch")
    authors = np.asarray(metadata["author_group_id"])
    components = np.asarray(index["split_group_id"])
    problems = np.asarray(metadata["problem_id"])
    pairs = np.asarray(metadata["pair_hash"])
    trajectories = np.array([f"{a}/{b}/{c}" for a,b,c in zip(authors, problems, index["language_before"])])
    hashes = {name: np.asarray(index[name]) for name in ("source_hash_before", "source_hash_after",
                                                         "normalized_hash_before", "normalized_hash_after")}
    graph = Groups()
    for author, component in sorted(set(zip(authors.tolist(), components.tolist()))):
        graph.union(f"author:{author}", f"group:{component}")
    joint_keys = np.array([graph.find(f"group:{value}") for value in components])
    counts = np.unique(joint_keys, return_counts=True)[1]
    giant = float(counts.max()/len(authors))
    records, sizes, jobs = [], [], []
    for seed in PLAN["seeds"]:
        data = index_and_folds(seed, index)
        historical = np.empty(len(authors), dtype=np.int8)
        for i, indexes in enumerate(data[-3:]):
            historical[indexes] = i
        author_only = split_keys(authors, seed)
        _, inverse = np.unique(authors, return_inverse=True)
        support = np.bincount(inverse * 3 + historical, minlength=3 * (inverse.max() + 1)).reshape(-1, 3)
        chosen = support.argmax(axis=1)
        intersection = np.where(chosen[inverse] == historical, historical, -1)
        configurations = {"problem_clone": historical, "author": author_only,
                          "problem_clone_author_purged": intersection}
        if giant < .55:
            configurations["problem_clone_author_connected"] = split_keys(joint_keys, seed)
        for name, assignment in configurations.items():
            train, val, test = (np.flatnonzero(assignment == i) for i in range(3))
            diagnostics = {"seed": seed, "protocol": name,
                           "exact_endpoints": intersection_counts(hashes["source_hash_before"], hashes["source_hash_after"], assignment),
                           "normalized_endpoints": intersection_counts(hashes["normalized_hash_before"], hashes["normalized_hash_after"], assignment),
                           "author_overlap": overlap(authors, assignment), "problem_overlap": overlap(problems, assignment),
                           "duplicate_pair_overlap": overlap(pairs, assignment), "trajectory_overlap": overlap(trajectories, assignment),
                           "retained_fraction": float(np.mean(assignment >= 0))}
            records.append(diagnostics)
            if name.startswith("problem_clone_author") and (
                diagnostics["author_overlap"] or diagnostics["problem_overlap"]
                or any(a for group in diagnostics["exact_endpoints"].values() for a in group.values())
                or any(a for group in diagnostics["normalized_endpoints"].values() for a in group.values())
            ):
                raise ValueError("Joint purging failed exact overlap audit")
            for part, rows in zip(("train", "validation", "test"), (train,val,test)):
                sizes.append({"seed": seed, "protocol": name, "partition": part, "retained": len(rows),
                              **{label: int(count) for label,count in zip(CLASSES, np.bincount(data[1][rows], minlength=9))}})
            if name != "problem_clone" and all(len(set(data[1][rows])) == 9 for rows in (train,val,test)):
                jobs.append((OUT/"leakage_prediction"/name/str(seed), (*data[:-3],train,val,test)))
    write_table(OUT / "leakage_support.csv", sizes)
    atomic_json(OUT / "leakage_designs.json", {"joint_giant_fraction": giant, "joint_components": len(counts),
                "archived_near_clone_edges_validated": audit_edges(index), "protocols": records,
                "scope": "Known clone components and raw/normalized endpoint checks; no new near-clone completeness claim.",
                "elapsed_seconds": time.monotonic() - started})
    for folder, data in jobs:
        for arm, feature in (("original", "legacy_full"), ("relational", "legacy_relational"),
                             ("l5", "l5")):
            predict_arm(folder, data, "code", arm, features[feature])


if __name__ == "__main__":
    main()
