"""Export measured PBS and extraction telemetry without extrapolation."""
import csv
import json
from pathlib import Path
import subprocess

import numpy as np

from deltacode.pbs import ROOT
from deltacode.quixbugs import write_csv


def run():
    path = ROOT / "results/profiling"
    path.mkdir(exist_ok=True)
    records = json.loads((ROOT / "artifacts/dispatch/jobs.json").read_text())
    jobs = [record["job"] for record in records.values() if record.get("job")]
    result = subprocess.run(["qstat", "-x", "-f", "-F", "json", *jobs],
                            capture_output=True, text=True, timeout=30, check=True)
    values = json.loads(result.stdout)["Jobs"]
    telemetry = []
    for job_id, info in values.items():
        usage = info.get("resources_used", {})
        allocation = info.get("Resource_List", {})
        telemetry.append({"job_id": job_id, "queue": info.get("queue"), "state": info.get("job_state"),
                          "exit_status": info.get("Exit_status"), "wall_time": usage.get("walltime"),
                          "cpu_time": usage.get("cput"), "cpu_percent": usage.get("cpupercent"),
                          "host_memory": usage.get("mem"), "allocated_cpus": allocation.get("ncpus"),
                          "allocated_gpus": allocation.get("ngpus", 0)})
    write_csv(path / "pbs_usage.csv", telemetry)
    with (ROOT / "results/quixbugs/timing.csv").open(newline="") as stream:
        samples = list(csv.DictReader(stream))
    measured = []
    for language in sorted(set(row["language"] for row in samples)):
        seconds = [float(row["seconds"]) for row in samples if row["language"] == language]
        measured.append({"language": language, "pairs": len(seconds), "mean_seconds": np.mean(seconds),
                         "median_seconds": np.median(seconds), "p95_seconds": np.quantile(seconds, .95),
                         "sd_seconds": np.std(seconds, ddof=1),
                         "pairs_per_second": len(seconds) / sum(seconds)})
    write_csv(path / "quixbugs_latency.csv", measured)


if __name__ == "__main__":
    run()
