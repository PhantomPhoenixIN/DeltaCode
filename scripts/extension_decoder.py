"""Run a pinned frozen decoder workload on a single scheduler-assigned GPU."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import time

from huggingface_hub import snapshot_download
from huggingface_hub.constants import HF_HUB_CACHE
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModel, AutoTokenizer

from deltacode.pbs import ROOT, atomic_json, file_digest
from deltacode.extension_v1.cohort import DATASET


def checkpoint(model, revision):
    if not re.fullmatch(r"Qwen/Qwen2\.5-Coder-(?:1\.5B|7B)", model):
        raise ValueError("Unsupported decoder model")
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("Require an exact model commit")
    inventory = json.loads((ROOT / "reports/model_registry.json").read_text())["models"]
    entry, = [item for item in inventory if item["model"] == model and item.get("revision") == revision]
    allowed = {"config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
               "model.safetensors.index.json", "LICENSE"}
    patterns = [file for file in entry["files"] if file in allowed or file.endswith(".safetensors")]
    kernels_gib = {"Qwen/Qwen2.5-Coder-1.5B": 12, "Qwen/Qwen2.5-Coder-7B": 27}
    free, _ = torch.cuda.mem_get_info(0)
    if free < kernels_gib[model] * 1024**3:
        raise RuntimeError("Insufficient verified GPU memory for this workload")
    cached = Path(HF_HUB_CACHE) / ("models--" + model.replace("/", "--")) / "snapshots" / revision
    if all((cached / name).is_file() for name in patterns):
        return cached
    cache = ROOT / "cache/extension_hf"
    cache.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(cache).free < 30 * 1024**3:
        raise RuntimeError("Insufficient shared storage for model acquisition")
    path = snapshot_download(model, revision=revision, allow_patterns=patterns, cache_dir=cache)
    root = Path(path)
    if root.name != revision or any(not (root / name).is_file() for name in patterns):
        raise ValueError("Checkpoint files or snapshot revision failed validation")
    return root


def endpoints(count, seed):
    table = pq.ParquetFile(DATASET)
    picked = np.sort(np.random.default_rng(seed).choice(table.metadata.num_rows, count, replace=False))
    columns = ["sample_id", "source_hash_before", "source_hash_after", "program_before", "program_after"]
    sources, sample_ids = {}, []
    offset = 0
    for batch in table.iter_batches(batch_size=2048, columns=columns):
        lo, hi = picked.searchsorted([offset, offset+len(batch)])
        for position in picked[lo:hi]-offset:
            row = {name: batch[name][int(position)].as_py() for name in columns}
            sample_ids.append(row["sample_id"])
            for side in ("before", "after"):
                code = row[f"program_{side}"]
                key = row[f"source_hash_{side}"]
                if sources.setdefault(key, code) != code:
                    raise ValueError("Endpoint digest maps to different source text")
        offset += len(batch)
    if len(sample_ids) != count:
        raise ValueError("Sample cardinality mismatch")
    return sample_ids, sources


def extract(tokenizer, model, code, length, batch_size):
    # Sort each block by untruncated token length for dynamic padding.
    tokens = tokenizer(code, add_special_tokens=True, verbose=False)["input_ids"]
    order = sorted(range(len(code)), key=lambda index: len(tokens[index]))
    width = model.config.hidden_size
    result = np.empty((len(code), width), dtype=np.float32)
    start = 0
    while start < len(order):
        indices = order[start:start+batch_size]
        data = tokenizer.pad({"input_ids": [tokens[i][:length] for i in indices]},
                             padding=True, return_tensors="pt")
        data = data.to("cuda:0")
        try:
            with torch.inference_mode():
                hidden = model(**data, use_cache=False).last_hidden_state
                last = data.attention_mask.sum(dim=1).clamp_min(1)-1
                result[indices] = hidden[torch.arange(len(indices), device="cuda:0"), last].float().cpu().numpy()
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size //= 2
            del data
            torch.cuda.empty_cache()
            continue
        start += len(indices)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite output in decoded embedding")
    return result, sum(len(row) > length for row in tokens), batch_size


def write_shard(path, keys, values, shortened):
    temp = path.with_suffix(".partial")
    with temp.open("wb") as stream:
        np.savez(stream, keys=np.array(keys), embeddings=values, truncated=shortened)
    temp.replace(path)


def run(config_path):
    config = json.loads(config_path.read_text())
    revision = config["revision"]
    model_id = config["model"]
    config_digest = file_digest(config_path)
    output = ROOT / "results/extension_v1/decoder" / config_digest
    output.mkdir(parents=True, exist_ok=True)
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Require one assigned BF16 CUDA device")
    identity = {"config_sha256": config_digest, "source_sha256": file_digest(DATASET),
                "program_sha256": file_digest(Path(__file__)), "model": model_id,
                "model_revision": revision, "tokenizer_revision": revision,
                "pooling": "last_non_padding_token", "input": "raw_program",
                "precision": "bf16_inference_float32_storage", "max_length": config["max_length"],
                "torch": torch.__version__, "sample_seed": config["seed"]}
    marker = output / "complete.json"
    if marker.is_file():
        previous = json.loads(marker.read_text())
        if previous["identity"] != identity:
            raise ValueError("Completed workload identity has changed")
        if all((output / shard["name"]).is_file() and file_digest(output / shard["name"]) == shard["sha256"]
               for shard in previous["shards"]):
            print("Validated completed workload", flush=True)
            return
    sample_ids, code = endpoints(config["sample_rows"], config["seed"])
    directory = checkpoint(model_id, revision)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    started = time.monotonic()
    model = AutoModel.from_pretrained(directory, local_files_only=True, trust_remote_code=False,
                                      use_safetensors=True, torch_dtype=torch.bfloat16).to("cuda:0").eval()
    torch.cuda.synchronize()
    loading_seconds = time.monotonic() - started
    if config["max_length"] > model.config.max_position_embeddings:
        raise ValueError("Configured context length exceeds model positions")
    extraction_started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    keys = sorted(code)
    batch_size = config["batch_size"]
    shards = []
    for index in range(0, len(keys), 256):
        block = keys[index:index+256]
        path = output / f"{index:06d}.npz"
        receipt_path = path.with_suffix(".json")
        if receipt_path.is_file() and path.is_file():
            verified = json.loads(receipt_path.read_text())
            if (verified["identity"] == identity and file_digest(path) == verified["sha256"]
                and verified["rows"] == len(block)):
                shards.append(verified)
                continue
        values, shortened, batch_size = extract(tokenizer, model, [code[key] for key in block],
                                                 config["max_length"], batch_size)
        write_shard(path, block, values, shortened)
        record = {"identity": identity, "name": path.name, "sha256": file_digest(path),
                  "rows": len(block), "truncated": shortened}
        atomic_json(receipt_path, record)
        shards.append(record)
        print(f"Endpoints {index+len(block)}/{len(keys)}", flush=True)
    torch.cuda.synchronize()
    atomic_json(marker, {"identity": identity, "pbs_job": os.getenv("PBS_JOBID"),
                "gpu": torch.cuda.get_device_name(0), "rows": len(sample_ids),
                "sample_ids": sample_ids, "unique_endpoints": len(keys), "shards": shards,
                "model_parameters": sum(p.numel() for p in model.parameters()),
                "loading_seconds": loading_seconds, "extraction_seconds": time.monotonic()-extraction_started,
                "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated()})
    print(f"RUN_STATUS=SUCCESS output={marker}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    run(parser.parse_args().config)
