"""Matched warm source-pair to host-vector measurements on one PBS node."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np
import pyarrow.parquet as pq

COHORT = Path("results/codenet_confirmatory_v2/cohort.parquet")
OUT = Path("results/codenet_confirmatory_v2/efficiency")
SEED = 2026
PER_LANGUAGE = 128
REPEATS = 3


def sample():
    columns = ["sample_id", "language_before", "split_group_id", "source_hash_before",
               "source_hash_after"]
    table = pq.read_table(COHORT, columns=columns)
    ids = table["sample_id"].to_pylist()
    languages = np.array(table["language_before"].to_pylist())
    selected = []
    groups = table["split_group_id"].to_pylist()
    for language in sorted(set(languages)):
        order = sorted(np.flatnonzero(languages == language),
                       key=lambda index: hashlib.sha256(f"{SEED}:{ids[index]}".encode()).digest())
        seen = set()
        for index in order:
            if groups[index] not in seen:
                seen.add(groups[index])
                selected.append(int(index))
            if len(seen) == PER_LANGUAGE:
                break
        if len(seen) != PER_LANGUAGE:
            raise ValueError(f"Insufficient connected groups for {language}")
    source = pq.read_table(COHORT, columns=["program_before", "program_after"])
    rows = source.take(selected).to_pylist()
    for index, row in zip(selected, rows, strict=True):
        row.update({name: table[name][index].as_py() for name in columns})
    return rows


def encoder(method):
    if method == "static":
        from deltacode.representation import local_vector, represent

        def encode(before, after, language):
            rep = represent(before, after, language)
            if not rep["available"]:
                raise ValueError(f"Unexpected parse failure for {language}")
            return np.array([*rep["signed"].values(), *rep["relative"].values(),
                             *local_vector(rep["events"]).values()], dtype=np.float32)
        return {"parser": version("tree-sitter")}, encode

    import torch
    from frozen_encoder import encode, setup
    from codebert_pilot import REVISION

    name, context = method.split("_")
    length = int(context)
    if name == "codebert":
        from transformers import AutoModel, AutoTokenizer

        config = {"revision": REVISION, "mode": "plain_encoder"}
        path = Path("content/models") / f"codebert-{REVISION}"
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModel.from_pretrained(path, local_files_only=True,
                                          use_safetensors=True, torch_dtype=torch.float16).to("cuda:0").eval()
    else:
        config, tokenizer, model = setup(name, "cuda:0")

    def pair(before, after, language):
        with torch.inference_mode():
            vectors, _ = encode(tokenizer, model, config["mode"], [before, after], length, "cuda:0")
            return vectors[1] - vectors[0]

    metadata = {**config, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
                "transformers": version("transformers"), "context": length}
    return metadata, pair


def profile(method):
    OUT.mkdir(exist_ok=True)
    rows = sample()
    output = OUT / f"{method}.json"
    identity = {
        "sample": hashlib.sha256(json.dumps(
            [[row[field] for field in ("sample_id", "source_hash_before", "source_hash_after")]
             for row in rows]).encode()).hexdigest(),
        "program": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "host": socket.gethostname(), "pbs": os.getenv("PBS_JOBID"), "method": method,
        "repeats": REPEATS,
    }
    if output.is_file():
        cached = json.loads(output.read_text())
        if cached["identity"] == identity and len(cached["rows"]) == len(rows):
            return
    metadata, encode = encoder(method)

    def run_pair(row):
        return encode(row["program_before"], row["program_after"], row["language_before"])

    for row in rows[::32]:
        run_pair(row)
    measurements = {row["sample_id"]: [] for row in rows}
    rng = np.random.default_rng(SEED)
    for repeat in range(REPEATS):
        for index in rng.permutation(len(rows)):
            row = rows[index]
            start = time.perf_counter_ns()
            vector = run_pair(row)
            elapsed = time.perf_counter_ns() - start
            if vector.dtype != np.float32 or not np.isfinite(vector).all():
                raise ValueError("Expected finite float32 pair vector")
            measurements[row["sample_id"]].append({"ns": elapsed, "bytes": vector.nbytes})
        print(f"method={method} repeat={repeat + 1} pairs={len(rows)}", flush=True)
    result = {"identity": identity, "metadata": metadata, "python": sys.version,
              "rows": [{"id": row["sample_id"], "language": row["language_before"],
                        "measurements": measurements[row["sample_id"]]} for row in rows]}
    replace_json(output, result)


def replace_json(path, result):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(path)


def summarize(methods):
    reports = [json.loads((OUT / f"{method}.json").read_text()) for method in methods]
    identity = reports[0]["identity"]
    for report in reports:
        for key in ("sample", "program", "host", "pbs", "repeats"):
            if report["identity"][key] != identity[key]:
                raise ValueError(f"Unmatched timing measurement for {key}")
    base = {row["id"]: row for row in reports[0]["rows"]}
    summary = []
    for method, report in zip(methods, reports, strict=True):
        rows = report["rows"]
        if {row["id"] for row in rows} != base.keys():
            raise ValueError("Unmatched sample IDs")
        for language in ("all", *sorted({row["language"] for row in rows})):
            subset = [row for row in rows if language in ("all", row["language"])]
            median = lambda row: np.median([m["ns"] for m in row["measurements"]]) / 1e6
            latency = [median(row) for row in subset]
            ratios = [value / median(base[row["id"]]) for row, value in zip(subset, latency, strict=True)]
            sizes = {m["bytes"] for row in subset for m in row["measurements"]}
            if len(sizes) != 1:
                raise ValueError(f"Inconsistent vector size for {method}")
            summary.append({"method": method, "language": language, "pairs": len(subset),
                            "median_ms": float(np.median(latency)), "p95_ms": float(np.quantile(latency, .95)),
                            "median_paired_latency_ratio_to_static": float(np.median(ratios)),
                            "float32_bytes_per_pair": sizes.pop()})
    replace_json(OUT / "evaluation.json", {"identity": identity, "summaries": summary})
    print(f"RUN_STATUS=SUCCESS path={OUT / 'evaluation.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("methods", nargs="+")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.methods)
    else:
        for method in args.methods:
            profile(method)
