"""Capture the current host allocation and exact installed Python packages."""
from datetime import datetime, timezone
import importlib.metadata as metadata
import json
import os
import re
import shutil
import socket
import subprocess
import sys

from deltacode.pbs import ROOT, atomic_json, file_digest


def probe(*args):
    try:
        return subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              timeout=20, check=False).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None


def main():
    audit = ROOT / "audit"
    utc = datetime.now(timezone.utc).isoformat()
    gpu_snapshot = json.loads((ROOT / "results/extension_v1/gpu_lease_92312.hn01_hardware.json").read_text())
    nodes = []
    pbs = probe("pbsnodes", "-aSj") or ""
    for line in pbs.splitlines()[3:]:
        fields = line.split()
        if len(fields) >= 9 and "/" in fields[8]:
            nodes.append({"node": fields[0], "state": fields[1], "memory_free_total": fields[5],
                          "cpus_free_total": fields[6], "gpus_free_total": fields[8]})
    allocation = {}
    for job in dict.fromkeys((os.getenv("PBS_JOBID"), "92306.hn01")):
        if job:
            selected = probe("qstat", "-f", job) or ""
            allocation = dict(re.findall(r"^\s*(Job_Name|Resource_List\.(?:mem|ncpus|ngpus)|exec_vnode) = (.*)$",
                                         selected, re.MULTILINE))
            if allocation:
                allocation["job_id"] = job
                break
    atomic_json(audit / "hardware_inventory.json", {"recorded_utc": utc, "host": socket.gethostname(),
        "cpu_affinity": len(os.sched_getaffinity(0)), "host_memory": probe("free", "-b"),
        "filesystem": dict(zip(("total", "used", "free"), shutil.disk_usage(ROOT))),
        "pbs_version": probe("qstat", "--version"), "interactive_allocation": allocation,
        "pbs_nodes": nodes, "local_nvidia_smi": probe("nvidia-smi", "-L"),
        "historical_device_probe": {"job": gpu_snapshot["pbs_job"], "host": gpu_snapshot["host"],
                                    **gpu_snapshot["torch"]}})
    packages = {dist.metadata["Name"]: dist.version for dist in metadata.distributions()}
    gpu_python = "/home/swaminathanj/research_artifacts/NameSem/env/bin/python"
    gpu_packages = subprocess.run(
        [gpu_python, "-m", "pip", "--disable-pip-version-check", "list", "--format=json"],
        capture_output=True, text=True, timeout=20, check=True,
    )
    atomic_json(audit / "environment_manifest.json", {"recorded_utc": utc, "python": sys.version,
        "executable": sys.executable, "package_versions": packages, "compiler": {
            "gcc": probe("gcc", "-dumpfullversion"), "g++": probe("g++", "-dumpfullversion"),
            "java": probe("java", "-version"), "javac": probe("javac", "-version")},
        "git_revision": probe("git", "rev-parse", "--verify", "HEAD") if
                         subprocess.run(["git", "rev-parse", "--verify", "HEAD"], capture_output=True).returncode == 0 else None,
        "compiler_environment": "local CPU session",
        "gpu_python": gpu_python, "gpu_packages": json.loads(gpu_packages.stdout),
        "lockfile_sha256": file_digest(ROOT / "requirements-lock.txt")})


if __name__ == "__main__":
    main()
