"""Local artifact workflow and OpenPBS dispatch entry point."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from .pbs import ROOT

ACTIONS = ("setup", "download", "validate-data", "test", "pilot", "extract", "baselines",
           "experiments", "ablations", "generalization", "statistics", "figures", "paper", "audit", "tssb")


def execute(*args):
    subprocess.run(args, check=True, cwd=ROOT)


def run_action(action, config):
    if action == "setup":
        execute(sys.executable, "-m", "pip", "install", "-r", "requirements-dev.txt")
        execute(sys.executable, "-m", "pip", "check")
    elif action == "download":
        execute("bash", "scripts/acquire_git.sh")
        execute("bash", "scripts/acquire_archives.sh")
        execute("bash", "scripts/cache_codebert.sh")
    elif action == "test":
        execute(sys.executable, "-m", "pytest", "-q")
    elif action in config["plans"]:
        execute(sys.executable, "-m", "deltacode.pbs", config["plans"][action])
    elif action in ("validate-data", "extract"):
        execute("sha256sum", "-c", "artifacts/quixbugs_protocol.sha256")
        execute(sys.executable, "-m", "deltacode.quixbugs")
        execute(sys.executable, "-m", "deltacode.controlled")
    elif action in ("statistics", "figures"):
        execute(sys.executable, "scripts/build_artifacts.py")
    elif action == "paper":
        execute(sys.executable, "scripts/confirmatory_report.py")
        execute(sys.executable, "scripts/build_artifacts.py")
        execute(sys.executable, "scripts/paper_figures.py")
        execute(sys.executable, "scripts/paper_sensitivity_tables.py")
        execute("bash", "scripts/build_paper.sh")
    elif action == "audit":
        execute(sys.executable, "scripts/build_artifacts.py")
        execute(sys.executable, "scripts/audit.py")
    else:
        raise SystemExit(f"{action}: confirmatory protocols remain incomplete. See artifacts/completion_matrix.csv.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments/full.yaml", type=Path)
    parser.add_argument("--gpus", default="auto", choices=["auto"])
    parser.add_argument("--cpu-workers", default="auto", choices=["auto"])
    parser.add_argument("--resume", action="store_true", help="Scheduler stages always resume by receipt")
    parser.add_argument("--stage", choices=ACTIONS)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    for stage in [args.stage] if args.stage else config["implemented_workflow"]:
        run_action(stage, config)
    if not args.stage:
        print("Implemented workflow finished. Confirmatory campaign status is in artifacts/completion_matrix.csv.")


if __name__ == "__main__":
    main()
