"""Measure cached neural endpoints and matched hybrid controls on a frozen pilot."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.decomposition import PCA

from deltacode.pbs import ROOT, atomic_json, file_digest
from .cohort import CLASSES, DATASET, HISTORICAL, OUT, split_assignment
from .design import matrices
from .evaluate import learner, metrics

CONFIG = ROOT / "configs/extension_v1/hybrid_pilot.json"
LEGACY_PROGRAM = "92c28d4eef81c2f0df155f38bed71baa325d4b10ac38493d1d9bec54101cde7e"


def endpoints(model, tokens, index, sampled):
    path = HISTORICAL / f"{model}_{tokens}.npz"
    with np.load(path, allow_pickle=False) as saved:
        keys, embeddings = saved["keys"], saved["embeddings"]
    return (*align_endpoints(keys, embeddings, index, sampled), file_digest(path))


def align_endpoints(keys, embeddings, index, sampled):
    supports = []
    for side in ("before", "after"):
        expected = np.asarray(index[f"source_hash_{side}"])[sampled]
        position = np.searchsorted(keys, expected)
        if np.any(position >= len(keys)) or not np.array_equal(keys[position], expected):
            raise ValueError("Frozen endpoint coverage mismatch")
        supports.append(embeddings[position].astype(np.float32))
    return supports


def decoder_endpoints(config_path, pilot, index, sampled):
    config = json.loads(config_path.read_text())
    config_sha = file_digest(config_path)
    path = OUT / "decoder" / config_sha / "complete.json"
    receipt = json.loads(path.read_text())
    identity = receipt["identity"]
    if (identity["config_sha256"] != config_sha or identity["source_sha256"] != file_digest(DATASET)
            or identity["model_revision"] != config["revision"] or identity["model"] != config["model"]
            or identity["max_length"] != pilot["tokens"]
            or receipt["sample_ids"] != np.asarray(index["sample_id"])[sampled].tolist()):
        raise ValueError("Decoder receipt does not match the frozen pilot")
    keys, vectors = [], []
    for shard in receipt["shards"]:
        shard_path = path.parent / shard["name"]
        if file_digest(shard_path) != shard["sha256"]:
            raise ValueError(f"Decoder shard checksum mismatch in {shard_path}")
        with np.load(shard_path, allow_pickle=False) as saved:
            matrix = saved["embeddings"]
            if matrix.ndim != 2 or len(matrix) != len(saved["keys"]) or len(matrix) != shard["rows"]:
                raise ValueError(f"Decoder shard shape mismatch in {shard_path}")
            keys.append(saved["keys"])
            vectors.append(matrix)
    keys = np.concatenate(keys)
    if len(keys) != receipt["unique_endpoints"] or np.any(keys[1:] <= keys[:-1]):
        raise ValueError("Decoder endpoints must be sorted and unique")
    sha = file_digest(path)
    return (*align_endpoints(keys, np.concatenate(vectors), index, sampled), sha)


def run(model, decoder_config=None):
    config = json.loads(CONFIG.read_text())
    started = time.monotonic()
    index, features = matrices()
    sampled = np.sort(np.random.default_rng(config["sample_seed"]).choice(len(index["sample_id"]),
                       size=config["sample_rows"], replace=False))
    if decoder_config is None:
        old, new, embedding_sha = endpoints(model, config["tokens"], index, sampled)
        metadata_sha = file_digest(HISTORICAL / f"{model}_{config['tokens']}.json")
    else:
        old, new, embedding_sha = decoder_endpoints(decoder_config, config, index, sampled)
        metadata_sha = file_digest(decoder_config)
    signed = new - old
    extension = features["l5"][sampled]
    arrays = pq.read_table(DATASET, columns=["lengths"])["lengths"].combine_chunks().values.to_numpy()
    lengths = arrays.reshape(-1, 3)[sampled]
    independent_noise = np.random.default_rng(42).normal(size=extension.shape).astype(np.float32)
    static = {"before": old, "after": new, "signed": signed, "absolute": np.abs(signed),
              "product": old * new, "endpoints": np.column_stack((old, new)), "static_l5": extension,
              "static_hybrid": np.column_stack((signed, extension)),
              "noise_hybrid": np.column_stack((signed, independent_noise)),
              "length_hybrid": np.column_stack((signed, lengths))}
    del features
    y = np.asarray([CLASSES.index(label) for label in index["label_value"]])[sampled]
    ids = np.asarray(index["sample_id"])[sampled]
    output = OUT / "hybrid_pilot" / model
    output.mkdir(parents=True, exist_ok=True)
    identity = {"config": file_digest(CONFIG), "cohort": file_digest(DATASET),
                "program": file_digest(Path(__file__)), "embedding_sha256": embedding_sha,
                "model_metadata_sha256": metadata_sha,
                "static_receipt_sha256": file_digest(OUT / "static/complete.json")}
    completed = {}
    for seed in config["split_seeds"]:
        marker = output / f"{seed}.json"
        prediction_path = output / f"{seed}.parquet"
        if marker.is_file():
            saved = json.loads(marker.read_text())
            # The endpoint loader changed. Preserve existing encoder fits from
            # the prior implementation when every other input matches.
            compatible = (decoder_config is None and
                          saved["identity"] == {**identity, "program": LEGACY_PROGRAM})
            if saved["identity"] != identity and not compatible:
                raise ValueError("Incompatible pilot checkpoint")
            if prediction_path.is_file() and file_digest(prediction_path) == saved["prediction_sha256"]:
                completed[str(seed)] = saved
                continue
        folds = split_assignment(index, seed)[sampled]
        train, val, test = (np.flatnonzero(folds == part) for part in range(3))
        if any(len(set(y[items])) != len(CLASSES) for items in (train, val, test)):
            raise ValueError(f"Pilot {seed} lacks full class support")
        designs = static.copy()
        for key in ("signed", "static_hybrid"):
            X = static[key]
            projector = PCA(n_components=config["projection_dimensions"], svd_solver="randomized", random_state=seed)
            designs[key + "_pca"] = projector.fit(X[train]).transform(X)
        records, outputs = {}, []
        for name, X in designs.items():
            fit = learner("logistic", seed, {"C": config["learner"]["C"]}).fit(X[train], y[train])
            confidence = fit.predict_proba(X[val]).max(1)
            threshold = float(np.quantile(confidence, .20))
            probability = fit.predict_proba(X[test])
            predicted = probability.argmax(1)
            keep = probability.max(1) >= threshold
            result = metrics(y[test], predicted, probability)
            result.update({"threshold": threshold, "test_coverage": float(keep.mean()),
                           "retained_accuracy": float((y[test][keep] == predicted[keep]).mean()) if keep.any() else None})
            records[name] = result
            outputs.append(pa.table({"sample_id": ids[test], "method": [name] * len(test), "label": y[test],
                          "prediction": predicted, "probability": probability.tolist(), "accepted": keep}))
        temp = prediction_path.with_suffix(".partial")
        pq.write_table(pa.concat_tables(outputs), temp)
        temp.replace(prediction_path)
        saved = {"identity": identity, "seed": seed, "prediction_sha256": file_digest(prediction_path),
                 "support": [len(train), len(val), len(test)], "metrics": records}
        atomic_json(marker, saved)
        completed[str(seed)] = saved
        print(f"{model} seed {seed} evaluated", flush=True)
    atomic_json(output / "complete.json", {"identity": identity, "results": completed,
                "pbs_job": os.getenv("PBS_JOBID"), "wall_seconds": time.monotonic()-started})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("model", nargs="?", choices=("graphcodebert", "unixcoder"))
    selection.add_argument("--decoder-config", type=Path)
    args = parser.parse_args()
    if args.decoder_config is None:
        run(args.model)
    else:
        run(args.decoder_config.stem, args.decoder_config)
