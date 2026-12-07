"""Extract static whole-file developer changes from the pinned Defects4J objects."""
from collections import Counter
import csv
from dataclasses import asdict
import json
import subprocess

import pyarrow as pa
import pyarrow.parquet as pq

from .apr_sources import DATA, PROJECT, snapshot, unpack, safe_path
from .multifile import FileChange, represent_patch
from .pbs import ROOT, atomic_json
from .quixbugs import write_csv

OUT = ROOT / "results/defects4j_static"
SOURCE = DATA / "defects4j"


def paths(patch):
    seen = set()
    lines = patch.splitlines()
    for index, line in enumerate(lines[:-1]):
        if line.startswith("--- ") and lines[index+1].startswith("+++ "):
            name = safe_path(line[4:])
            if safe_path(lines[index+1][4:]) != name or name in seen:
                raise ValueError("unsupported_path_change")
            seen.add(name)
    if not seen:
        raise ValueError("no_production_paths")
    return sorted(seen)


def run():
    unpack()
    OUT.mkdir(parents=True, exist_ok=True)
    projects = SOURCE / "framework/projects"
    revision = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
    digest = ROOT / "artifacts/defects4j_source_archive.sha256"
    with (ROOT / "logs/defects4j_repos_acquisition.log").open(errors="replace") as stream:
        lines = stream.read().splitlines()
        candidates = [line for line in lines if line.endswith("  content/datasets/releases/defects4j-repos-v3.zip")]
    if candidates:
        digest.write_text(candidates[-1] + "\n")
    outputs, excluded, observed = [], [], []
    for project in sorted(PROJECT):
        index = projects / project / "active-bugs.csv"
        if not index.exists():
            continue
        with index.open(newline="") as stream:
            for row in csv.DictReader(stream):
                bug = row["bug.id"]
                patch = projects / project / "patches" / f"{bug}.src.patch"
                identifier = dict(project=project, bug=bug,
                                  revision_before=row["revision.id.buggy"], revision_after=row["revision.id.fixed"])
                try:
                    changes = []
                    for name in paths(patch.read_text()):
                        before = snapshot(project, identifier["revision_before"], name)
                        after = snapshot(project, identifier["revision_after"], name)
                        changes.append(FileChange(name, "java", before, after))
                    evidence = represent_patch(changes)
                    if not evidence["available"]:
                        raise ValueError("unavailable_parse")
                except (ValueError, OSError, subprocess.TimeoutExpired) as error:
                    excluded.append(dict(**identifier, reason=str(error)))
                    continue
                outputs.append(dict(**identifier, dataset_revision=revision,
                                    files=[asdict(change) for change in changes]))
                observed.append(dict(**identifier, files=len(changes),
                                     nonzero_signed=sum(bool(v) for v in evidence["signed"].values()),
                                     local_observations=sum(evidence["local"].values())))
        print(f"{project} eligible_total={len(outputs)}", flush=True)
    if not outputs:
        raise ValueError("No reconstructable Defects4J developer source pairs")
    temp = OUT / "patches.partial"
    pq.write_table(pa.Table.from_pylist(outputs), temp)
    temp.replace(OUT / "patches.parquet")
    write_csv(OUT / "patch_observations.csv", observed)
    if excluded:
        write_csv(OUT / "exclusions.csv", excluded)
    atomic_json(OUT / "summary.json", {"dataset_revision": revision, "pairs": len(outputs),
                                      "excluded": len(excluded), "projects": dict(Counter(row["project"] for row in outputs)),
                                      "multifile_pairs": sum(len(row["files"]) > 1 for row in outputs)})


if __name__ == "__main__":
    run()
