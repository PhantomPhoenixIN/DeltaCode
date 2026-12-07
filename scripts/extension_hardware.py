"""Capture CPU and GPU resource diagnostics in the allocated environment."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def probe(command):
    if not shutil.which(command[0]):
        return {"available": False}
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    return {"exit_status": result.returncode, "stdout": result.stdout, "stderr": result.stderr}


def allocation():
    job_id = os.getenv("PBS_JOBID")
    if not job_id:
        return None
    result = probe(["qstat", "-f", "-F", "json", job_id])
    if result.get("exit_status") != 0:
        return {"job_id": job_id, "verified": False}
    job = json.loads(result["stdout"])["Jobs"][job_id]
    return {key: job[key] for key in ("job_state", "Resource_List", "resources_used", "exec_vnode")
            if key in job}


parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
parser.add_argument("--require-gpu", action="store_true")
args = parser.parse_args()
report = {"host": platform.node(), "python": sys.version, "executable": sys.executable,
          "cpu_affinity_count": len(os.sched_getaffinity(0)),
          "pbs_job": os.getenv("PBS_JOBID"), "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
          "gpu": probe(["nvidia-smi"]), "gpu_list": probe(["nvidia-smi", "-L"]),
          "topology": probe(["nvidia-smi", "topo", "-m"]),
          "cpu": probe(["lscpu"]), "memory": probe(["free", "-h"]), "disk": probe(["df", "-h", "."]),
          "scheduler": probe(["pbsnodes", "-aSj"]),
          "tools": {tool: shutil.which(tool) for tool in (
              "gcc", "g++", "clang", "llvm-config", "make", "cmake", "java", "mvn", "gradle",
              "docker", "podman", "git", "git-lfs", "qsub", "sbatch")},
          "allocation": allocation()}
try:
    import torch
except ImportError:
    report["torch"] = {"available": False}
else:
    report["torch"] = {"version": torch.__version__, "cuda_build": torch.version.cuda,
                       "available": torch.cuda.is_available(), "devices": []}
    for device in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(device)
        with torch.cuda.device(device):
            value = torch.ones((16, 16), dtype=torch.bfloat16, device=f"cuda:{device}")
            torch.cuda.synchronize()
            assert float((value @ value)[0, 0]) == 16
            report["torch"]["devices"].append({"name": properties.name, "memory_bytes": properties.total_memory,
                "capability": [properties.major, properties.minor], "bf16": torch.cuda.is_bf16_supported()})
if args.require_gpu and len(report["torch"].get("devices", [])) != 1:
    raise RuntimeError("Expected one assigned CUDA device")
args.output.parent.mkdir(parents=True, exist_ok=True)
partial = args.output.with_suffix(".partial")
partial.write_text(json.dumps(report, indent=2) + "\n")
partial.replace(args.output)
