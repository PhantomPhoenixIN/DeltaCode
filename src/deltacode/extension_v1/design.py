"""Build cumulative extension matrices while retaining historical coordinates."""
import json

import numpy as np
import pyarrow.parquet as pq

from deltacode.pbs import file_digest
from .cohort import DATASET, OUT, load_index
from .features import CHANNELS


def matrices(pilot=None):
    index = load_index()
    directory = OUT / (f"pilot_{pilot}" if pilot else "static")
    receipt = json.loads((directory / "complete.json").read_text())
    if receipt["identity"]["dataset_sha256"] != file_digest(DATASET):
        raise ValueError("Feature shard dataset mismatch")
    n = receipt["rows"]
    if not pilot and n != len(index["sample_id"]):
        raise ValueError("Feature coverage differs from historical cohort")
    legacy = pq.read_table(DATASET, columns=["vector"])["vector"].combine_chunks()
    legacy = legacy.values.to_numpy().reshape(-1, 180)
    transformed = {key: [] for key in CHANNELS}
    offset = 0
    ids = []
    for record in receipt["shards"]:
        path = directory / record["path"]
        if file_digest(path) != record["sha256"]:
            raise ValueError(f"Feature shard checksum mismatch: {path}")
        end = offset + record["rows"]
        with np.load(path, allow_pickle=False) as shard:
            shard_ids = shard["sample_id"].tolist()
            if not pilot and shard_ids != index["sample_id"][offset:end]:
                raise ValueError("Feature row order or membership mismatch")
            ids.extend(shard_ids)
            if not shard["available"].all():
                raise ValueError(f"Static extraction coverage gate failed: {record['coverage']}")
            for key in transformed:
                transformed[key].append(shard[key])
        offset = end
    if offset != n or len(set(ids)) != n:
        raise ValueError("Incomplete extraction receipt")
    if pilot:
        order = {sample: i for i, sample in enumerate(index["sample_id"])}
        positions = [order[sample] for sample in ids]
        index = {key: [values[i] for i in positions] for key, values in index.items()}
        legacy = legacy[positions]
    blocks = {key: np.concatenate(parts) for key, parts in transformed.items()}
    signed = legacy[:, :45]
    absolute = np.abs(signed)
    l1 = np.column_stack((blocks["l0"], blocks["structure"], np.abs(blocks["raw_ast"]), absolute))
    l2 = np.column_stack((l1, legacy[:, :90]))
    l3 = np.column_stack((l2, legacy[:, 90:], blocks["context"]))
    l4 = np.column_stack((l3, blocks["relational"]))
    return index, {
        "signed": signed, "absolute": absolute, "signed_absolute": np.column_stack((signed, absolute)),
        "local": legacy[:, 90:], "legacy_full": legacy, "raw_ast": blocks["raw_ast"],
        "l0": blocks["l0"], "l1": l1, "l2": l2, "l3": l3, "l4": l4,
        "l5": np.column_stack((l4, blocks["dependency"])),
        "legacy_relational": np.column_stack((legacy, blocks["relational"])),
        "legacy_dependency": np.column_stack((legacy, blocks["relational"], blocks["dependency"])),
    }


if __name__ == "__main__":
    from deltacode.pbs import atomic_json
    from .cohort import CLASSES, CONFIG
    from .collisions import group_rows, refinement, summarize

    index, features = matrices()
    languages = np.array(index["language_before"])
    labels = np.array([CLASSES.index(x) for x in index["label_value"]])
    records = {}
    partitions = {}
    for name, X in features.items():
        partitions[name] = group_rows(X)
        records[name] = {}
        for language in ("all", *sorted(set(languages))):
            mask = languages == language if language != "all" else slice(None)
            groups = np.unique(partitions[name][mask], return_inverse=True)[1]
            records[name][language] = summarize(groups, labels[mask], len(CLASSES))
    progression = {}
    comparisons = list(zip(("l0", "l1", "l2", "l3", "l4"), ("l1", "l2", "l3", "l4", "l5")))
    comparisons.extend((("legacy_full", "legacy_relational"), ("legacy_relational", "legacy_dependency")))
    for prior, current in comparisons:
        start = records[prior]["all"]["mixed_label_pairs"]
        remaining = records[current]["all"]["mixed_label_pairs"]
        progression[f"{prior}->{current}"] = {
            "added_groups": refinement(partitions[prior], partitions[current]),
            "resolved_mixed_label_pairs": start - remaining,
            "fraction_resolved": (start - remaining) / start if start else None,
        }
    atomic_json(OUT / "collisions.json", {"representation": records, "refinement": progression,
                "static_receipt_sha256": file_digest(OUT / "static/complete.json"),
                "config_sha256": file_digest(CONFIG)})
