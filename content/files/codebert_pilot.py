"""Pinned frozen CodeBERT extraction with deterministic content cache shards."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModel, AutoTokenizer

REVISION = "99d7ef814601faaf7bdc2f774ffa7dade4f4d828"


def atomic_array(path, **arrays):
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
    temporary.replace(path)


def run(max_length, device, dataset, prefix):
    start = time.monotonic()
    table = pq.read_table(dataset, columns=[
        "program_before", "program_after", "source_hash_before", "source_hash_after"]).to_pylist()
    sources = {row["source_hash_" + side]: row["program_" + side]
               for row in table for side in ("before", "after")}
    keys = sorted(sources)
    input_hash = hashlib.sha256("".join(keys).encode()).hexdigest()
    model_path = Path("content/models/codebert-" + REVISION)
    model = AutoModel.from_pretrained(model_path, local_files_only=True,
                                      use_safetensors=True, torch_dtype=torch.float16).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    configuration = f"{REVISION}:{input_hash}:{max_length}:{torch.__version__}:fp16:masked_mean_v1"
    cache = Path("cache/codebert") / hashlib.sha256(configuration.encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    chunks = []
    batch = 32
    truncated = 0
    torch.cuda.reset_peak_memory_stats(device)
    for start_id in range(0, len(keys), 128):
        group = keys[start_id:start_id+128]
        shard = cache / f"{start_id}.npz"
        if shard.exists():
            with np.load(shard) as stored:
                if (stored["keys"].tolist() == group
                    and stored["embeddings"].shape == (len(group), model.config.hidden_size)
                    and np.isfinite(stored["embeddings"]).all()):
                    chunks.append(stored["embeddings"])
                    truncated += int(stored["truncated"])
                    continue
        index, rows, block_truncated = 0, [], 0
        while index < len(group):
            piece = group[index:index+batch]
            code = [sources[key] for key in piece]
            try:
                tokens = tokenizer(code, max_length=max_length, padding=True,
                                   truncation=True, return_tensors="pt").to(device)
                with torch.inference_mode():
                    states = model(**tokens).last_hidden_state.float()
                    mask = tokens.attention_mask.unsqueeze(-1)
                    embeddings = (states * mask).sum(1) / mask.sum(1).clamp_min(1)
                    rows.append(embeddings.cpu().numpy())
            except torch.cuda.OutOfMemoryError:
                if batch <= 1:
                    raise
                batch //= 2
                torch.cuda.empty_cache()
                continue
            block_truncated += sum(len(tokens) > max_length for tokens in
                                   tokenizer(code, verbose=False)["input_ids"])
            index += len(piece)
        array = np.concatenate(rows)
        if not np.isfinite(array).all():
            raise RuntimeError("Nonfinite embeddings")
        atomic_array(shard, keys=np.array(group), embeddings=array, truncated=block_truncated)
        chunks.append(array)
        truncated += block_truncated
        print(f"length={max_length} completed={start_id + len(group)}/{len(keys)}", flush=True)
    atomic_array(Path(f"{prefix}_{max_length}.npz"),
                 keys=np.array(keys), embeddings=np.concatenate(chunks))
    result = {"repository": "microsoft/codebert-base", "revision": REVISION,
              "tokenizer_revision": REVISION, "precision": "float16 with float32 mean",
              "pooling": "attention-mask mean", "maximum_input_length": max_length,
              "parameters": sum(parameter.numel() for parameter in model.parameters()),
              "unique_programs": len(keys), "truncated_programs": truncated,
              "input_hash": input_hash, "seconds_including_load": time.monotonic() - start,
              "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device)}
    path = Path(f"{prefix}_{max_length}.json")
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("max_length", type=int, choices=(256, 512))
    parser.add_argument("device")
    parser.add_argument("--dataset", default="results/codenet_pilot/samples.parquet")
    parser.add_argument("--prefix", default="results/codebert_pilot")
    args = parser.parse_args()
    run(args.max_length, args.device, args.dataset, args.prefix)
