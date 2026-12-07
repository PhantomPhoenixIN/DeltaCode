"""Extract fixed features to resume-safe, verified row-group shards."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from deltacode.pbs import atomic_json, file_digest
from .cohort import DATASET, OUT, provenance
from .features import CHANNELS, extract


def extract_row(row):
    return extract(row["program_before"], row["program_after"], row["language_before"])


def run(workers, limit):
    started = time.monotonic()
    identity = provenance()
    identity["program_sha256"] = {path.name: file_digest(path) for path in
                                  (Path(__file__), Path(__file__).with_name("features.py"),
                                   Path(__file__).with_name("cohort.py"))}
    identity["limit"] = limit
    output = OUT / (f"pilot_{limit}" if limit else "static")
    output.mkdir(parents=True, exist_ok=True)
    dataset = pq.ParquetFile(DATASET)
    shard_list = []
    if limit:
        selected = np.sort(np.random.default_rng(42).choice(dataset.metadata.num_rows,
                           size=min(limit, dataset.metadata.num_rows), replace=False))
    offset = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch_index, batch in enumerate(dataset.iter_batches(batch_size=2048, columns=[
                "sample_id", "program_before", "program_after", "language_before"])):
            if limit:
                start, end = selected.searchsorted([offset, offset + len(batch)])
                positions = selected[start:end] - offset
                offset += len(batch)
                if not len(positions):
                    continue
                batch = batch.take(pa.array(positions))
            rows = batch.to_pylist()
            name = f"{batch_index:04d}"
            shard = output / f"{name}.npz"
            marker = output / f"{name}.json"
            if marker.is_file():
                recorded = json.loads(marker.read_text())
                if recorded["identity"] != identity:
                    raise ValueError(f"Incompatible extraction checkpoint {marker}")
                if shard.is_file() and file_digest(shard) == recorded["sha256"]:
                    shard_list.append(recorded)
                    continue
            records = list(pool.map(extract_row, rows, chunksize=16))
            arrays = {"sample_id": np.array([row["sample_id"] for row in rows])}
            arrays["available"] = np.array([row["available"] for row in records])
            for key, columns in CHANNELS.items():
                arrays[key] = np.asarray([row.get(key, [0] * len(columns)) for row in records], dtype=np.float32)
            temporary = shard.with_suffix(".partial")
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, **arrays)
            temporary.replace(shard)
            counts = Counter(row.get("reason", "available") for row in records)
            recorded = {"identity": identity, "path": shard.name, "sha256": file_digest(shard),
                        "rows": len(rows), "coverage": dict(counts)}
            atomic_json(marker, recorded)
            shard_list.append(recorded)
            print(name, len(rows), dict(counts), flush=True)
    atomic_json(output / "complete.json", {"identity": identity, "shards": shard_list,
                "rows": sum(row["rows"] for row in shard_list), "wall_seconds": time.monotonic() - started,
                "workers": workers, "pbs_job": os.environ.get("PBS_JOBID")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int)
    options = parser.parse_args()
    if options.workers < 1 or options.limit is not None and options.limit < 1:
        parser.error("positive worker and pilot limits required")
    run(options.workers, options.limit)
