"""Measure signed recoding effects by language and observed token edit size."""
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from deltacode.codenet_confirm import bootstrap
from deltacode.extension_v1.cohort import OUT, SEEDS, load_index
from deltacode.extension_v1.features import LEXICAL
from deltacode.pbs import ROOT, file_digest

RESULTS = ROOT / "results/extension_v2"


def patched_cost(index):
    directory = OUT / "static"
    identity = json.loads((directory / "complete.json").read_text())
    column = LEXICAL.index("token_edit_cost")
    start = 0
    blocks = []
    for shard in identity["shards"]:
        path = directory / shard["path"]
        if file_digest(path) != shard["sha256"]:
            raise ValueError(f"Invalid feature shard {path}")
        with np.load(path, allow_pickle=False) as data:
            end = start + shard["rows"]
            if data["sample_id"].tolist() != index["sample_id"][start:end]:
                raise ValueError("Misaligned token edits")
            blocks.append(data["l0"][:, column])
            start = end
    return np.concatenate(blocks)


def predictions(arm):
    path = ROOT / arm["prediction_path"]
    if file_digest(path) != arm["prediction_sha256"]:
        raise ValueError(f"Invalid directional prediction {path}")
    return pq.read_table(path, columns=["sample_id", "actual", "group", "predicted"])


def main():
    index = load_index()
    position = {sample: i for i, sample in enumerate(index["sample_id"])}
    language = np.array(index["language_before"])
    cost = patched_cost(index)
    if len(cost) != len(language) or np.any(cost < 0):
        raise ValueError("Unexpected token edit cost coverage")
    rows = []
    for seed in SEEDS:
        path = RESULTS / "direction_grid" / str(seed) / "complete.json"
        receipt = json.loads(path.read_text())
        before, after = (predictions(receipt["models"][name]) for name in ("signed", "signed_channels"))
        identifiers = ["sample_id", "actual", "group"]
        if not before.select(identifiers).equals(after.select(identifiers)):
            raise ValueError("Mismatched directional prediction pairs")
        selected = [position[sample] for sample in before["sample_id"].to_pylist()]
        langs, sizes = language[selected], cost[selected]
        labels, groups, baseline, enriched = (table[column].to_numpy() for table, column in
            [(before, "actual"), (before, "group"), (before, "predicted"), (after, "predicted")])
        strata = [("language", lang, langs == lang) for lang in sorted(set(langs))]
        strata.extend([("token edit cost", "0-4", sizes <= 4),
                       ("token edit cost", "5-16", (sizes >= 5) & (sizes <= 16)),
                       ("token edit cost", "17+", sizes >= 17)])
        for name, label, mask in strata:
            estimate = bootstrap(seed, labels[mask], enriched[mask], baseline[mask], groups[mask])
            rows.append({"stratifier": name, "stratum": label, "test_rows": int(mask.sum()),
                         "class_support": json.dumps(np.bincount(labels[mask], minlength=9).tolist()),
                         "receipt": str(path.relative_to(ROOT)), **estimate})
    file = RESULTS / "directional_subgroups.csv"
    partial = file.with_suffix(".partial")
    with partial.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(file)
    print(f"{len(rows)} exploratory within-split comparisons")


if __name__ == "__main__":
    main()
