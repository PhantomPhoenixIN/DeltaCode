"""Dispatch independent stages and reconcile them against OpenPBS and receipts."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
from contextlib import ExitStack
import re
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / "artifacts" / "dispatch"
GPU_CAP = 2
CPU_CAP = 16
PROJECT_CPU_JOBS = {
    "DeltaCode", "deltacode_ctl", "deltacode_d4j", "deltacode_apr", "dc_apr_eval",
    "dc_code_controls", "dc_codenet_lexical", "dc_codenet_digest", "dc_new_encoders",
    "dc_swe_verified", "dc_swe_lomo", "dc_gumtree", "dc_d4j_static",
    "dc_research_watch", "dc_codenet_regroup", "dc_codenet_dups", "dc_codenet_cal", "dc_codenet_coll",
}
_VERIFIED = {}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def read_plan(path):
    plan = json.loads(path.read_text())
    stages = plan["stages"]
    ordered = {}
    for stage in stages:
        name = stage["name"]
        if name in ordered or not re.fullmatch(r"[a-z][a-z0-9_-]*", name):
            raise ValueError(f"Invalid or repeated stage {name}")
        parents = stage.get("depends_on", [])
        if not set(parents) <= ordered.keys():
            raise ValueError(f"{name} must list dependencies earlier in plan")
        if stage["kind"] not in {"cpu", "gpu"}:
            raise ValueError(f"Invalid resource kind for {name}")
        if not 1 <= stage["wall_hours"] <= 96 or not 1 <= stage["cpus"] <= CPU_CAP:
            raise ValueError(f"Invalid resource request for {name}")
        if stage["kind"] == "gpu" and stage.get("gpus", 1) not in {1, 2}:
            raise ValueError(f"Invalid GPU allocation for {name}")
        if not stage["outputs"] or not all(
            Path(p).parts[:1] == ("results",) and ".." not in Path(p).parts
            for p in stage["outputs"]
        ):
            raise ValueError(f"Invalid output paths for {name}")
        ordered[name] = {**stage, "id": digest({
            "stage": stage, "revision": plan["revision"],
            "parents": [ordered[p]["id"] for p in parents],
        })}
    outputs = [p for stage in stages for p in stage["outputs"]]
    if len(outputs) != len(set(outputs)):
        raise ValueError("Stage output paths must be unique")
    return ordered


def command(*args):
    return subprocess.run(args, capture_output=True, text=True, timeout=30, check=True).stdout


def stable_hash(path):
    stat = path.stat()
    key = stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
    cached = _VERIFIED.get(path)
    if cached is None or cached[0] != key:
        cached = key, file_digest(path)
        _VERIFIED[path] = cached
    return cached[1]


def receipt_valid(stage):
    receipt = STATE / (stage["id"] + ".receipt.json")
    if not receipt.exists():
        return False
    values = json.loads(receipt.read_text())
    return values.get("id") == stage["id"] and set(values["outputs"]) == set(stage["outputs"]) and all(
        (ROOT / path).is_file() and stable_hash(ROOT / path) == checksum
        for path, checksum in values["outputs"].items()
    )


def lock_idle_gpu(locks, *, wait_seconds=None, min_free_mib=None):
    """Select an idle GPU when PBS reserves a count without assigning a device."""
    deadline = None if wait_seconds is None else time.monotonic() + wait_seconds
    fields = "uuid,memory.used,memory.free,utilization.gpu"
    format_option = "--format=csv,noheader,nounits"
    while True:
        inventory = command("nvidia-smi", f"--query-gpu={fields}", format_option)
        active = set()
        if min_free_mib is not None:
            active = set(command("nvidia-smi", "--query-compute-apps=gpu_uuid",
                                 format_option).split())
        for row in inventory.splitlines():
            uuid, used, free, utilization = (field.strip() for field in row.split(","))
            if not re.fullmatch(r"GPU-[0-9a-fA-F-]+", uuid):
                continue
            if min_free_mib is None and int(used) > 16:
                continue
            if min_free_mib is not None and (uuid in active or int(free) < min_free_mib or int(utilization)):
                continue
            lock = open(f"/tmp/deltacode-{os.getuid()}-{uuid}.lock", "a")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            with ExitStack() as candidate:
                candidate.enter_context(lock)
                checked = command("nvidia-smi", "-i", uuid, f"--query-gpu={fields}", format_option)
                _, used, free, utilization = (field.strip() for field in checked.strip().split(","))
                if min_free_mib is None:
                    idle = int(used) <= 16
                else:
                    processes = command("nvidia-smi", "-i", uuid, "--query-compute-apps=gpu_uuid", format_option)
                    idle = not processes.strip() and int(free) >= min_free_mib and int(utilization) == 0
                if idle:
                    locks.enter_context(candidate.pop_all())
                    return uuid
        if deadline is not None:
            print(f"GPU inventory (UUID, used MiB, free MiB, utilization %): {inventory.strip()!r}; "
                  f"GPUs with compute processes: {sorted(active)}", flush=True)
            if time.monotonic() >= deadline:
                raise RuntimeError("Timed out waiting for a usable GPU in the PBS allocation")
        print("Waiting for an idle GPU on the assigned node", flush=True)
        time.sleep(30)


def worker(stage_path):
    with ExitStack() as locks:
        run_worker(stage_path, locks)


def run_worker(stage_path, locks):
    stage = json.loads(stage_path.read_text())
    if receipt_valid(stage):
        return
    environment = os.environ.copy()
    threads = str(min(stage["cpus"], len(os.sched_getaffinity(0))))
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[variable] = threads
    environment["TOKENIZERS_PARALLELISM"] = "false"
    if stage["kind"] == "gpu":
        if stage.get("gpus", 1) == 2 and not environment.get("CUDA_VISIBLE_DEVICES"):
            assigned = command("nvidia-smi", "--query-gpu=index", "--format=csv,noheader").splitlines()
            if len(assigned) != 2 or len(set(assigned)) != 2:
                raise RuntimeError("Two-GPU allocation did not cover every visible device")
            environment["CUDA_VISIBLE_DEVICES"] = ",".join(assigned)
        devices = environment.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if len(set(devices)) != stage.get("gpus", 1) or any(d in {"", "-1", "NoDevFiles"} for d in devices):
            gpu_file = environment.get("PBS_GPUFILE")
            assigned = Path(gpu_file).read_text().splitlines() if gpu_file else []
            match = re.search(r"-gpu([0-9]+)$", assigned[0]) if len(assigned) == 1 else None
            if stage.get("gpus", 1) != 1:
                raise RuntimeError("OpenPBS did not expose an unambiguous GPU assignment")
            if match:
                environment["CUDA_VISIBLE_DEVICES"] = match.group(1)
            elif stage.get("select_idle_gpu") and os.getenv("PBS_JOBID"):
                environment["CUDA_VISIBLE_DEVICES"] = lock_idle_gpu(locks)
            else:
                raise RuntimeError("OpenPBS did not expose an unambiguous GPU assignment")
    else:
        environment["CUDA_VISIBLE_DEVICES"] = ""
    print(json.dumps({"stage": stage["name"], "command": stage["command"],
                      "job": os.getenv("PBS_JOBID"), "threads": threads,
                      "cuda": environment["CUDA_VISIBLE_DEVICES"]}), flush=True)
    run_log = ROOT / "logs" / f"worker.{stage['name']}.{os.getenv('PBS_JOBID', 'local')}.log"
    with run_log.open("a") as stream:
        subprocess.run(stage["command"], env=environment, cwd=ROOT, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)
    output_hashes = {}
    for path in stage["outputs"]:
        artifact = ROOT / path
        if not artifact.is_file() or artifact.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty output {artifact}")
        output_hashes[path] = file_digest(artifact)
    atomic_json(STATE / (stage["id"] + ".receipt.json"),
                {"id": stage["id"], "outputs": output_hashes})


def submit(stage, attempt):
    identifier = stage["id"]
    definition = STATE / (identifier + ".json")
    atomic_json(definition, stage)
    worker_script = ROOT / "run_on_astra" / "dispatch_worker.pbs"
    job_name = "dc" + identifier[:12]
    log_prefix = ROOT / "logs" / f"{job_name}.{attempt}"
    resource = f"select=1:ncpus={stage['cpus']}:mem={stage.get('memory_gb', 4)}gb"
    if stage["kind"] == "gpu":
        resource += f":ngpus={stage.get('gpus', 1)}"
    print(f"Submitting {stage['name']} (attempt {attempt})", flush=True)
    return command("qsub", "-N", job_name, "-q", stage["kind"] + "q",
                   "-l", resource, "-l", f"walltime={stage['wall_hours']:02d}:00:00",
                   "-o", str(log_prefix) + ".out", "-e", str(log_prefix) + ".err",
                   "-v", f"DELTACODE_STAGE={definition}", str(worker_script)).strip()


def available_gpu_nodes():
    nodes = json.loads(command("pbsnodes", "-a", "-F", "json"))["nodes"]
    capacity = []
    for node in nodes.values():
        total = node.get("resources_available", {})
        used = node.get("resources_assigned", {})
        if "gpuq" not in total.get("Qlist", "").split(",") or node["state"] not in {"free", "job-sharing"}:
            continue
        def free(resource):
            return int(total.get(resource, 0)) - int(used.get(resource, 0))
        if free("ngpus") > 0:
            capacity.append({"gpus": free("ngpus"), "cpus": free("ncpus")})
    return capacity


def eligible_gpu_node(stage, capacity):
    return next((node for node in capacity
                 if node["gpus"] >= stage.get("gpus", 1) and node["cpus"] >= stage["cpus"]), None)


def tick(stages, records):
    jobs = json.loads(command("qstat", "-x", "-f", "-F", "json")).get("Jobs", {})
    active_jobs = {job: value for job, value in jobs.items()
                   if value["job_state"] not in {"F", "X", "M"}
                   and value.get("Job_Owner", "").split("@")[0] == os.getenv("USER")
                   and re.fullmatch(r"dc[0-9a-f]{12}", value.get("Job_Name", ""))}
    gpu_count = sum(int(job["Resource_List"].get("ngpus", 0)) for job in active_jobs.values())
    cpu_count = sum(int(job["Resource_List"].get("ncpus", 0)) for job in active_jobs.values())
    cpu_count += sum(int(job["Resource_List"].get("ncpus", 0)) for job in jobs.values()
                     if job["job_state"] in {"R", "E", "Q"}
                     and job.get("Job_Owner", "").split("@")[0] == os.getenv("USER")
                     and job.get("Job_Name") in PROJECT_CPU_JOBS)
    capacity = available_gpu_nodes() if any(stage["kind"] == "gpu" for stage in stages.values()) else []
    terminal = {"COMPLETED", "FAILED", "BLOCKED"}
    statuses = {}
    for name, stage in stages.items():
        key = stage["id"]
        gpu_node = eligible_gpu_node(stage, capacity) if stage["kind"] == "gpu" else None
        record = records.setdefault(key, {"attempt": 0, "status": "PLANNED"})
        matching = next((job for job, info in active_jobs.items()
                         if info.get("Job_Name") == "dc" + key[:12]), None)
        if matching:
            record.update(job=matching, attempt=max(1, record["attempt"]), status="RUNNING")
        elif receipt_valid(stage):
            record.update(status="COMPLETED")
        elif record.get("job") and record["job"] not in jobs:
            record.update(status="BLOCKED")
        elif record["attempt"] >= stage.get("attempts", 2):
            record.update(status="FAILED")
        elif any(statuses[p] in {"FAILED", "BLOCKED"} for p in stage.get("depends_on", [])):
            record.update(status="BLOCKED")
        elif (all(statuses[p] == "COMPLETED" for p in stage.get("depends_on", []))
              and cpu_count + stage["cpus"] <= CPU_CAP
              and (stage["kind"] == "cpu" or (
                  (gpu_node is not None or stage.get("queue_for_gpu", False))
                  and gpu_count + stage.get("gpus", 1) <= GPU_CAP))):
            attempt = record["attempt"] + 1
            record.update(attempt=attempt, status="SUBMITTING")
            atomic_json(STATE / "jobs.json", records)
            record.update(job=submit(stage, attempt), status="RUNNING")
            atomic_json(STATE / "jobs.json", records)
            cpu_count += stage["cpus"]
            if stage["kind"] == "gpu":
                reserved = stage.get("gpus", 1)
                gpu_count += reserved
                if gpu_node is not None:
                    gpu_node["gpus"] -= reserved
                    gpu_node["cpus"] -= stage["cpus"]
        else:
            record.update(status="PLANNED")
        statuses[name] = record["status"]
    atomic_json(STATE / "jobs.json", records)
    print(json.dumps(statuses), flush=True)
    return all(status in terminal for status in statuses.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("plan", type=Path)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)
    if args.worker:
        worker(args.plan)
        return
    stages = read_plan(args.plan)
    with (STATE / "controller.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = STATE / "jobs.json"
        records = json.loads(state.read_text()) if state.exists() else {}
        while True:
            try:
                finished = tick(stages, records)
                if finished:
                    if any(records[stage["id"]]["status"] != "COMPLETED" for stage in stages.values()):
                        raise SystemExit(1)
                    return
                if args.once:
                    return
            except (subprocess.SubprocessError, json.JSONDecodeError) as error:
                print(f"Scheduler query or submission failed: {error}", file=sys.stderr, flush=True)
                if args.once:
                    raise
            time.sleep(45)


if __name__ == "__main__":
    main()
