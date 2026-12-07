"""Run the pinned DeltaCode workloads in one PBS GPU allocation."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time

from deltacode.pbs import ROOT, atomic_json, file_digest, lock_idle_gpu

STATE = ROOT / "artifacts/extension_v1/gpu_lease"
WORK = ROOT / "configs/extension_v1/gpu_workloads"
GPU_PYTHON = Path("/home/swaminathanj/research_artifacts/NameSem/env/bin/python")
PRIMARY = ROOT / "scripts/extension_decoder.py"
DONE = ROOT / "results/extension_v1/decoder"
JOB = os.environ["PBS_JOBID"]


def assigned_device(locks):
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    if visible and re.fullmatch(r"(?:[0-9]+|GPU-[a-fA-F0-9-]+|MIG-[a-fA-F0-9-]+)", visible):
        return visible
    gpu_file = os.getenv("PBS_GPUFILE")
    if gpu_file:
        assigned = Path(gpu_file).read_text().splitlines()
        match = re.search(r"-gpu([0-9]+)$", assigned[0]) if len(assigned) == 1 else None
        if match:
            return match.group(1)
    if visible is not None:
        raise RuntimeError(f"Unexpected scheduler CUDA device assignment {visible!r}")
    # Older PBS installations reserve a device count without exposing a device
    # index. Reuse DeltaCode's guarded idle-device selection in the allocation.
    return lock_idle_gpu(locks, wait_seconds=180, min_free_mib=27 * 1024)


def status(phase, **details):
    atomic_json(STATE / f"{JOB}.json", {"job": JOB, "host": socket.gethostname(),
                "phase": phase, "updated_epoch": time.time(), **details})


def main():
    STATE.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        status("WAITING_FOR_DEVICE")
        try:
            device = assigned_device(locks)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            status("DEVICE_ASSIGNMENT_ERROR", error=str(error))
            raise
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": device}
        status("DEVICE_ASSIGNED", device=device)
        report = subprocess.run(
            [str(GPU_PYTHON), str(ROOT / "scripts/extension_hardware.py"),
             f"results/extension_v1/gpu_lease_{JOB}_hardware.json", "--require-gpu"],
            cwd=ROOT, env=env, check=False,
        )
        if report.returncode:
            status("DEVICE_VALIDATION_FAILED", device=device, exit_code=report.returncode)
            return report.returncode
        print(f"Validated GPU {device} for {JOB}", flush=True)
        finished = {}
        for config in sorted(WORK.glob("*.json")):
            key = file_digest(config)
            status("RUNNING", device=device, config=config.name, config_sha256=key, workloads=finished)
            log = ROOT / "logs" / f"extension_decoder.{config.stem}.{JOB}.log"
            with log.open("a") as stream:
                result = subprocess.run([str(GPU_PYTHON), str(PRIMARY), str(config)],
                                        cwd=ROOT, env=env, stdout=stream,
                                        stderr=subprocess.STDOUT, check=False)
            receipt = DONE / key / "complete.json"
            completed = result.returncode == 0 and receipt.is_file()
            finished[key] = {"config": config.name, "exit_code": result.returncode,
                             "receipt": str(receipt.relative_to(ROOT)) if completed else None,
                             "status": "COMPLETED" if completed else "FAILED"}
            print(json.dumps(finished[key]), flush=True)
        succeeded = bool(finished) and all(record["status"] == "COMPLETED" for record in finished.values())
        status("COMPLETED" if succeeded else "FAILED", device=device, workloads=finished)
        return 0 if succeeded else 1


if __name__ == "__main__":
    raise SystemExit(main())
