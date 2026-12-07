"""Validate the assigned CUDA device without loading research data."""
import json
from pathlib import Path
import subprocess

import torch

if torch.cuda.device_count() != 2:
    raise RuntimeError("Expected two scheduler-assigned CUDA devices")
for index in range(2):
    data = torch.arange(16, device=f"cuda:{index}").square()
    assert data.sum().item() == 1240
info = torch.cuda.get_device_properties(0)
result = {"torch": torch.__version__, "cuda_build": torch.version.cuda,
          "devices_validated": 2, "device": info.name, "vram_bytes": info.total_memory,
          "bf16": torch.cuda.is_bf16_supported(),
          "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                             "--format=csv,noheader"], text=True).splitlines()[0]}
destination = Path("results/gpu_diagnostic.json")
temporary = destination.with_suffix(".partial")
temporary.write_text(json.dumps(result, indent=2))
temporary.replace(destination)
print(result, flush=True)
