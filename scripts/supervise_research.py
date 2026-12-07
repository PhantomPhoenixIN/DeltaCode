"""Renewable OpenPBS monitor and artifact publisher for the unattended study."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from deltacode.pbs import ROOT, STATE, atomic_json, read_plan, receipt_valid

JOB = os.getenv("PBS_JOBID")
CONFIG = ROOT / "configs/experiments/unattended.json"
DESTINATION = ROOT / "artifacts/unattended_status.json"
TERMINAL = {"F", "X", "M"}
POLL_SECONDS = 90
LEASE_SECONDS = 23 * 60 * 60


def history():
    result = subprocess.run(["qstat", "-x", "-f", "-F", "json"],
                            capture_output=True, check=True, text=True, timeout=30)
    return json.loads(result.stdout).get("Jobs", {})


def tracked_results(config, jobs):
    results = {}
    for name, identifier in config["tracked_jobs"].items():
        job = jobs.get(identifier, {})
        artifact = ROOT / config["artifact_checks"][name]
        state = job.get("job_state")
        if state in TERMINAL and job.get("Exit_status") not in (None, 0):
            status = "FAILED"
        elif artifact.is_file() and (state in TERMINAL or state is None):
            status = "COMPLETED"
        elif state is None or state in TERMINAL:
            status = "BLOCKED"
        elif state in ("R", "E"):
            status = "RUNNING"
        else:
            status = "PLANNED"
        results[name] = {"pbs_job": identifier, "pbs_state": state, "phase": status,
                         "exit_status": job.get("Exit_status"), "artifact_present": artifact.is_file()}
    return results


def downstream(config):
    stages = read_plan(ROOT / config["downstream_plan"])
    registry = STATE / "jobs.json"
    values = json.loads(registry.read_text()) if registry.is_file() else {}
    return {
        name: ("COMPLETED" if receipt_valid(stage) else
               values.get(stage["id"], {}).get("status", "PLANNED"))
        for name, stage in stages.items()
    }


def refresh():
    for target in ("paper", "audit"):
        process = subprocess.run(["make", target], cwd=ROOT, timeout=300)
        if process.returncode:
            print(f"{target} refresh exited {process.returncode}", flush=True)
            return False
    return True


def submit_monitor():
    logs = ROOT / "logs"
    timestamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    result = subprocess.run([
        "qsub", "-W", f"depend=afterany:{JOB}", "-o", str(logs / f"supervisor.{timestamp}.out"),
        "-e", str(logs / f"supervisor.{timestamp}.err"), str(ROOT / "run_on_astra/supervise_research.pbs")
    ], capture_output=True, check=True, text=True, timeout=30)
    print(f"Renewal scheduled as {result.stdout.strip()}", flush=True)


def monitor():
    config = json.loads(CONFIG.read_text())
    launched = time.monotonic()
    previous = None
    failures = 0
    while True:
        try:
            tracked = tracked_results(config, history())
            phases = downstream(config)
            active = any(record["phase"] in {"RUNNING", "PLANNED"} for record in tracked.values())
            signature = json.dumps([tracked, phases], sort_keys=True)
            if signature != previous:
                generated = refresh()
                atomic_json(DESTINATION, {
                    "monitor_job": JOB, "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "supervisor_state": "RUNNING" if active else "IMPLEMENTED_CAMPAIGN_TERMINAL",
                    "study_complete": False, "tracked_jobs": tracked,
                    "downstream_stage_status": phases, "report_rebuilt": generated,
                    "remaining_research": config["remaining_research"],
                })
                print(signature, flush=True)
                if generated:
                    previous = signature
            if not active and previous == signature:
                return
            if time.monotonic() - launched >= LEASE_SECONDS:
                submit_monitor()
                return
            failures = 0
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            failures += 1
            print(f"Monitor poll failed ({failures}): {error}", flush=True)
            if time.monotonic() - launched >= LEASE_SECONDS:
                submit_monitor()
                return
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    lockfile = ROOT / "artifacts/unattended.lock"
    with lockfile.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monitor()
