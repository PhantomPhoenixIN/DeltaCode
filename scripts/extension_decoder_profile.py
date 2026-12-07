"""Measure warm Qwen extraction latency and throughput on shared inputs."""
from contextlib import ExitStack
from hashlib import sha256
import json
import os
import time

from deltacode.pbs import ROOT, atomic_json, file_digest
from extension_gpu_lease import WORK, assigned_device


def main():
    with ExitStack() as locks:
        os.environ["CUDA_VISIBLE_DEVICES"] = assigned_device(locks)
        profile()


def profile():
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    from extension_decoder import DATASET, checkpoint, endpoints, extract

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Profiling requires one BF16 CUDA device")
    _, programs = endpoints(5000, 42)
    keys = sorted(programs)
    chosen = np.random.default_rng(42).choice(len(keys), size=64, replace=False)
    selected = [keys[int(index)] for index in chosen]
    code = [programs[key] for key in selected]
    output = ROOT / "results/extension_v1/decoder_profile" / os.environ["PBS_JOBID"]
    output.mkdir(parents=True, exist_ok=True)
    cohort_sha = file_digest(DATASET)

    for path in sorted(WORK.glob("*.json")):
        config = json.loads(path.read_text())
        directory = checkpoint(config["model"], config["revision"])
        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        tokenizer.padding_side = "right"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModel.from_pretrained(directory, local_files_only=True, trust_remote_code=False,
                                          use_safetensors=True, torch_dtype=torch.bfloat16).to("cuda:0").eval()
        length = config["max_length"]

        def timed(programs, batch_size):
            torch.cuda.synchronize()
            start = time.perf_counter()
            _, _, actual_batch = extract(tokenizer, model, programs, length, batch_size)
            torch.cuda.synchronize()
            if actual_batch != batch_size:
                raise RuntimeError("CUDA memory pressure changed the requested profile batch size")
            return time.perf_counter() - start

        timed(code[:8], 8)
        timed(code[:1], 1)
        torch.cuda.reset_peak_memory_stats()
        singles = [timed([program], 1) for program in code]
        batches = [timed(code, 8) for _ in range(3)]
        record = {
            "model": config["model"], "revision": config["revision"], "config_sha256": file_digest(path),
            "source_sha256": cohort_sha,
            "profile_program_sha256": file_digest(ROOT / "scripts/extension_decoder_profile.py"),
            "extraction_program_sha256": file_digest(ROOT / "scripts/extension_decoder.py"),
            "endpoint_keys_sha256": sha256("\n".join(selected).encode()).hexdigest(),
            "endpoints": len(code), "max_length": length, "batch_size": 8,
            "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
            "precision": "bf16_inference_float32_storage",
            "single_endpoint_seconds": singles, "batch_pass_seconds": batches,
            "median_endpoint_latency_ms": 1000 * float(np.median(singles)),
            "p95_endpoint_latency_ms": 1000 * float(np.quantile(singles, 0.95)),
            "median_endpoints_per_second": len(code) / float(np.median(batches)),
            "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(),
        }
        atomic_json(output / path.name, record)
        print(config["model"], "timing collected", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
