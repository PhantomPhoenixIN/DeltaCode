"""Verify all recorded clone edges are co-located or entirely excluded."""
from collections import defaultdict
import csv
import json

import pyarrow.parquet as pq

from deltacode.codenet_regroup import OUT, REVISED
from deltacode.pbs import atomic_json


def grouped(path):
    values = pq.read_table(path, columns=["sample_id", "split_group_id"]).to_pydict()
    return dict(zip(values["sample_id"], values["split_group_id"]))


old = grouped(OUT / "cohort.parquet")
new = grouped(REVISED / "cohort.parquet")
relations = defaultdict(set)
for sample, revised in new.items():
    relations[old[sample]].add(revised)
if any(len(groups) != 1 for groups in relations.values()):
    raise ValueError("A frozen problem component was split by regrouping")
with (OUT / "duplicate_audit/candidates.csv").open() as stream:
    verified = 0
    for edge in csv.DictReader(stream):
        left, right = relations[edge["group"]], relations[edge["other_group"]]
        if left != right:
            raise ValueError("Residual duplicate endpoints occupy distinct v2 components")
        verified += 1
for seed in (42,123,2026,3407,7777):
    assignments = pq.read_table(REVISED / str(seed) / "splits.parquet").to_pydict()
    if len(assignments["sample_id"]) != len(new) or set(assignments["sample_id"]) != set(new):
        raise ValueError("Incomplete v2 split assignment")
    fold = {}
    for sample, group, partition in zip(assignments["sample_id"], assignments["group"], assignments["partition"]):
        if group != new[sample] or fold.setdefault(group, partition) != partition:
            raise ValueError("Residual duplicate group crosses a v2 fold")
atomic_json(REVISED / "leakage_validation.json", {"verified_residual_edges": verified,
                                                 "revised_rows": len(new), "v1_rows": len(old)})
