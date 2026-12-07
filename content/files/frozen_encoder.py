"""Full-cohort frozen pretrained encoders with content-indexed atomic shards."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer, RobertaModel, T5EncoderModel

from codebert_pilot import atomic_array


def setup(name, device):
    config = json.loads(Path("configs/experiments/encoder_revisions.json").read_text())[name]
    model_path = Path("content/models") / f'{name}-{config["revision"]}'
    metadata = json.loads((model_path / "provenance.json").read_text())
    if metadata["revision"] != config["revision"]:
        raise ValueError("Checkpoint revision mismatch")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=False)
    model_type = T5EncoderModel if config["mode"] == "t5_encoder" else RobertaModel
    options = {"is_decoder": True} if config["mode"] == "encoder_only" else {}
    if model_type is RobertaModel:
        options["add_pooling_layer"] = False
    model = model_type.from_pretrained(model_path, local_files_only=True, use_safetensors=True,
                                       torch_dtype=torch.float16, **options).to(device).eval()
    return config, tokenizer, model


def encode(tokenizer, model, mode, code, length, device):
    if mode == "encoder_only":
        tokens = [tokenizer.tokenize(source) for source in code]
        sequences = [[tokenizer.cls_token, "<encoder-only>", tokenizer.sep_token] +
                     row[:length-4] + [tokenizer.sep_token] for row in tokens]
        values = [tokenizer.convert_tokens_to_ids(row) for row in sequences]
        ids = torch.full((len(values), max(map(len, values))), tokenizer.pad_token_id,
                         dtype=torch.long, device=device)
        for i, row in enumerate(values):
            ids[i, :len(row)] = torch.tensor(row, device=device)
        mask = ids.ne(tokenizer.pad_token_id)
        states = model(input_ids=ids, attention_mask=mask[:, None, :] & mask[:, :, None],
                       use_cache=False).last_hidden_state
        truncated = sum(len(row)+4 > length for row in tokens)
    else:
        raw = tokenizer(code, verbose=False)["input_ids"]
        batch = tokenizer(code, max_length=length, padding=True, truncation=True,
                          return_tensors="pt").to(device)
        mask = batch.attention_mask
        states = model(**batch).last_hidden_state
        truncated = sum(len(row) > length for row in raw)
    pool = (states.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
    return pool.cpu().numpy(), truncated


def run(args):
    start = time.monotonic()
    config, tokenizer, model = setup(args.model, args.device)
    results = Path(os.environ.get("DELTACODE_RESULT_DIR", "results/codenet_confirmatory"))
    table = pq.read_table(results / "cohort.parquet", columns=[
        "program_before", "program_after", "source_hash_before", "source_hash_after"]).to_pylist()
    sources = {row[f"source_hash_{side}"]: row[f"program_{side}"] for row in table for side in ("before", "after")}
    keys = sorted(sources)
    signature = hashlib.sha256((
        config["revision"] + config["mode"] + str(args.length) + "".join(keys) + ":fp16-masked-v1"
    ).encode()).hexdigest()
    path = Path("cache/confirmatory_encoders") / signature
    path.mkdir(parents=True, exist_ok=True)
    width = model.config.hidden_size
    features = np.empty((len(keys), width), dtype=np.float32)
    truncated = 0
    batch_size = 32
    torch.cuda.reset_peak_memory_stats(args.device)
    for start_id in range(0, len(keys), 256):
        block = keys[start_id:start_id+256]
        shard = path / f"{start_id}.npz"
        region = slice(start_id, start_id+len(block))
        if shard.exists():
            with np.load(shard) as data:
                if (data["keys"].tolist() == block and data["embeddings"].shape == (len(block), width)
                    and np.isfinite(data["embeddings"]).all()):
                    features[region] = data["embeddings"]
                    truncated += int(data["truncated"])
                    continue
        offset, count = 0, 0
        while offset < len(block):
            batch = [sources[key] for key in block[offset:offset+batch_size]]
            try:
                with torch.inference_mode():
                    encoded, shortened = encode(tokenizer, model, config["mode"], batch, args.length, args.device)
            except torch.cuda.OutOfMemoryError:
                if batch_size == 1:
                    raise
                batch_size //= 2
                torch.cuda.empty_cache()
                continue
            features[start_id+offset:start_id+offset+len(batch)] = encoded
            count += shortened
            offset += len(batch)
        if not np.isfinite(features[region]).all():
            raise ValueError("Invalid embedding")
        atomic_array(shard, keys=np.array(block), embeddings=features[region], truncated=count)
        truncated += count
        if start_id % 4096 == 0:
            print(f"{args.model} context={args.length} processed={start_id+len(block)}/{len(keys)}", flush=True)
    out = results / f"{args.model}_{args.length}"
    atomic_array(out.with_suffix(".npz"), keys=np.array(keys), embeddings=features)
    temporary = out.with_suffix(".partial")
    temporary.write_text(json.dumps({**config, "max_context": args.length,
                                      "unique_programs": len(keys), "truncated": truncated,
                                      "precision": "float16, fp32 pooling",
                                      "parameters": sum(p.numel() for p in model.parameters()),
                                      "seconds": time.monotonic()-start,
                                      "gpu_peak_bytes": torch.cuda.max_memory_allocated(args.device)}, indent=2))
    temporary.replace(out.with_suffix(".json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["graphcodebert", "unixcoder", "codet5"])
    parser.add_argument("length", type=int, choices=[256, 512])
    parser.add_argument("device")
    run(parser.parse_args())
