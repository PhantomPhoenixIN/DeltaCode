"""Refit cached frozen encoder controls with explicit optimizer diagnostics."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse

from common import DATASET, OUT, PLAN, ROOT, finished, index_and_folds
from prediction import join, predict_arm, scaled
from deltacode.extension_v1.cohort import HISTORICAL
from deltacode.extension_v1.design import matrices
from deltacode.pbs import STATE, atomic_json, file_digest, read_plan


def endpoints(encoder, index):
    path = HISTORICAL / f"{encoder}_256.npz"
    relative = str(path.relative_to(ROOT))
    stage, = (stage for stage in read_plan(ROOT / "configs/experiments/confirmatory_v2.json").values()
              if relative in stage["outputs"])
    receipt = json.loads((STATE / f"{stage['id']}.receipt.json").read_text())
    digest = file_digest(path)
    if receipt["outputs"].get(relative) != digest:
        raise ValueError(f"Frozen cache checksum mismatch: {path}")
    with np.load(path, allow_pickle=False) as archive:
        keys, equivalent = archive["keys"], archive["embeddings"]
    order = []
    for side in ("before", "after"):
        expected = np.asarray(index[f"source_hash_{side}"])
        rows = np.searchsorted(keys, expected)
        if (rows >= len(keys)).any() or not np.array_equal(keys[rows], expected):
            raise ValueError("Frozen endpoint not found")
        order.append(rows)
    return equivalent[order[0]], equivalent[order[1]], digest, relative


def fit_encoder(encoder, seeds):
    index, static = matrices()
    old, new, digest, cache = endpoints(encoder, index)
    signed = new - old
    lengths = pq.read_table(DATASET, columns=["lengths"])["lengths"].combine_chunks().values.to_numpy()
    lengths = lengths.reshape(-1, 3)
    for seed in seeds:
        destination = OUT / "prediction" / str(seed)
        data = index_and_folds(seed, index)
        train = data[-3]
        metadata = {"file": cache, "sha256": digest}
        atomic_json(destination / f"{encoder}_manifest.json", metadata)
        primary = encoder == "graphcodebert"
        prefix = "" if primary else f"{encoder}_"
        neural = scaled(signed, train)
        l5 = scaled(static["l5"], train)
        for setting in (("code", "known") if primary else ("code",)):
            predict_arm(destination, data, setting, prefix + "encoder", neural, prepared=True)
            predict_arm(destination, data, setting, prefix + "encoder_l5", join(neural, l5), prepared=True)
        if primary:
            for name, block in (
                ("encoder_length", lengths), ("encoder_original", static["legacy_full"]),
                ("encoder_roles", static["legacy_relational"][:, 180:]),
                ("encoder_original_roles", static["legacy_relational"]),
            ):
                if not finished(destination, "code", name):
                    predict_arm(destination, data, "code", name, join(neural, scaled(block, train)), prepared=True)
            for rng_seed in (PLAN["noise_seed"], PLAN["noise_seed"] + 1, PLAN["noise_seed"] + 2):
                name = f"encoder_noise_{rng_seed}"
                if not finished(destination, "code", name):
                    noise = np.random.default_rng(rng_seed).standard_normal(l5.shape, dtype=np.float32)
                    predict_arm(destination, data, "code", name, join(neural, scaled(noise, train)), prepared=True)


def lexical_fusion(seed):
    folder = OUT / "prediction" / str(seed)
    if not (folder / "lexical_input.json").exists():
        raise FileNotFoundError("Run the lexical stage first")
    path = folder / "selected_lexical.npz"
    entrance = json.loads((folder / "lexical_input.json").read_text())
    if entrance["sha256"] != file_digest(path):
        raise ValueError("Lexical feature cache checksum mismatch")
    data = index_and_folds(seed)
    index, _, _, _, _, _, train, _, _ = data
    checked_index, static = matrices()
    if checked_index["sample_id"] != index["sample_id"]:
        raise ValueError("Static matrix membership changed")
    lexical = sparse.load_npz(path)
    old, new, _, _ = endpoints("graphcodebert", index)
    neural = scaled(new - old, train)
    l5 = scaled(static["l5"], train)
    for setting in ("code", "known"):
        predict_arm(folder, data, setting, "lexical_encoder", join(lexical, neural), prepared=True)
        predict_arm(folder, data, setting, "lexical_encoder_l5", join(lexical, neural, l5), prepared=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("encoder", choices=("codebert", "graphcodebert", "unixcoder", "codet5", "lexical"))
    parser.add_argument("--seeds", nargs="+", type=int, default=PLAN["seeds"])
    args = parser.parse_args()
    if args.encoder == "lexical":
        for seed in args.seeds:
            lexical_fusion(seed)
    else:
        fit_encoder(args.encoder, args.seeds)
