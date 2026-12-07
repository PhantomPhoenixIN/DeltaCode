import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

def capture(*command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=15)
        return dict(exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr)
    except (OSError, subprocess.TimeoutExpired) as error:
        return dict(error=str(error))

def save(name, data):
    Path(f"artifacts/environment/{name}.json").write_text(json.dumps(data, indent=2) + "\n")

save("hardware", {key: capture(*command) for key, command in {
    "kernel": ["uname", "-a"], "cpu": ["lscpu"], "cpu_count": ["nproc"],
    "memory": ["free", "-h"], "storage": ["df", "-h", "."], "gpu": ["nvidia-smi"],
}.items()})
save("software", {
    "os": platform.freedesktop_os_release(), "python": sys.version,
    "python_executable": sys.executable, "git": capture("git", "--version"),
    "tools": {name: shutil.which(name) for name in
              "git-lfs curl wget unzip tar gcc g++ make cmake pkg-config java javac mvn gradle perl sqlite3 qsub qstat bwrap podman apptainer pdflatex".split()},
    "network": capture("git", "ls-remote", "https://github.com/jkoppel/QuixBugs.git", "HEAD"),
})
save("resource_limits", {
    "affinity": sorted(os.sched_getaffinity(0)),
    "cgroup": Path("/proc/self/cgroup").read_text(),
    "scheduler": {key: os.getenv(key) for key in
                  ("PBS_JOBID", "PBS_NCPUS", "PBS_NGPUS", "CUDA_VISIBLE_DEVICES", "SLURM_CPUS_PER_TASK")},
    "quota": capture("lfs", "quota", "-u", str(os.getuid()), "/home"),
    "queues": capture("qstat", "-Q"),
})
