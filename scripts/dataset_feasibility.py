"""Inventory upstream release evidence without executing benchmark code."""
from collections import Counter
import csv
import json
from pathlib import Path
import re
import subprocess

from deltacode.pbs import ROOT, atomic_json, file_digest
from deltacode.quixbugs import write_csv

BASE = ROOT / "content/datasets"
OUTPUT = ROOT / "data/manifests"


def collect():
    artifacts = []
    defects = BASE / "defects4j/framework/projects"
    if defects.is_dir():
        for project in sorted(defects.iterdir()):
            patches = sorted((project / "patches").glob("*.src.patch"))
            artifacts.extend({"source": "Defects4J", "id": f"{project.name}/{p.name.split('.')[0]}",
                              "unit": "released_production_patch", "sha256": file_digest(p),
                              "modified_files": len(re.findall(rb"^diff --git ", p.read_bytes(), re.M))}
                             for p in patches)
    bugs = BASE / "bugsinpy/projects"
    if bugs.is_dir():
        for path in sorted(bugs.glob("*/bugs/*/bug.info")):
            relative = path.relative_to(bugs)
            artifacts.append({"source": "BugsInPy", "id": f"{relative.parts[0]}/{relative.parts[2]}",
                              "unit": "released_bug_metadata",
                              "sha256": file_digest(path), "modified_files": ""})
    labels = BASE / "ODSExperiment/PatchLabels.csv"
    if labels.is_file():
        with labels.open(newline="", errors="replace") as stream:
            reader = csv.reader(stream)
            header = next(reader)
            dataset = {"header": header, "rows": sum(bool(row) for row in reader),
                       "sha256": file_digest(labels), "status": "label_provenance_audit_pending"}
    else:
        dataset = {"status": "packed_artifact_pending"}
    appt = BASE / "APPT/dataset"
    release = BASE / "releases"
    observed_archives = {
        item.name: {"sha256": file_digest(item), "bytes": item.stat().st_size}
        for item in release.glob("*") if item.is_file() and not item.name.endswith(".partial")
    }
    atomic_json(OUTPUT / "upstream_inventory.json", {
        "record_types": dict(Counter(item["source"] for item in artifacts)),
        "ods_label_table": dataset,
        "appt_pickle_artifacts": len(list(appt.rglob("*.pkl"))),
        "verified_release_files": observed_archives,
    })
    if artifacts:
        write_csv(OUTPUT / "upstream_record_inventory.csv", artifacts)


if __name__ == "__main__":
    collect()
