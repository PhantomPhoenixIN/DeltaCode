"""Submit or inspect the versioned extension campaign on OpenPBS."""
import argparse
from fnmatch import fnmatch
import json
from pathlib import Path
import subprocess

from deltacode.pbs import ROOT, atomic_json, digest, read_plan

CAMPAIGN = ROOT / "configs/extension_v1/campaign.json"


def select(plan, patterns, disable_gpu):
    ordered = read_plan(plan)
    selected = set()

    def include(name):
        if name not in selected:
            selected.add(name)
            for parent in ordered[name]["depends_on"]:
                include(parent)

    for name, stage in ordered.items():
        if (not patterns or any(fnmatch(name, pattern) for pattern in patterns)) and not (
                disable_gpu and stage["kind"] == "gpu"):
            include(name)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=["mandatory", "extended"], default="mandatory")
    parser.add_argument("--gpus", choices=["auto", "0", "1"], default="auto",
                        help="the implemented GPU probe allocates one device through PBS")
    parser.add_argument("--filter", action="append", default=[])
    parser.add_argument("--resume", action="store_true", help="reuse compatible, verified checkpoints")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.tier == "extended":
        parser.error("Extended tier is planned. Use the experiment matrix for current coverage.")
    selected = select(CAMPAIGN, args.filter, args.gpus == "0")
    if not selected:
        parser.error("No implemented stages match the requested filter")
    plan = json.loads(CAMPAIGN.read_text())
    plan["stages"] = [row for row in plan["stages"] if row["name"] in selected]
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    # The immutable PBS stage identities and content receipts make every run resumable.
    registry = ROOT / "artifacts/extension_v1"
    registry.mkdir(parents=True, exist_ok=True)
    file = registry / f"campaign-{digest(plan)[:16]}.json"
    atomic_json(file, plan)
    read_plan(file)
    completed = subprocess.run(["qsub", "-v", f"DELTACODE_PLAN={file}",
                                str(ROOT / "run_on_astra/extension_controller.pbs")],
                               cwd=ROOT, check=True, capture_output=True, text=True)
    job = completed.stdout.strip()
    atomic_json(registry / f"submission-{job}.json", {"job": job, "plan": str(file.relative_to(ROOT))})
    print(job)


if __name__ == "__main__":
    main()
