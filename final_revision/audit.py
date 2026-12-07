"""Verify frozen input identities and reconstruct published numeric references."""

import csv
import hashlib
import json
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import numpy as np
import pyarrow.parquet as pq

from common import DATASET, HERE, ROOT, OUT, write_table
from deltacode.extension_v1.cohort import HISTORICAL, SEEDS, audit_edges, load_index, provenance, split_assignment
from deltacode.pbs import atomic_json, file_digest

def records(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def verify_ancestry():
    subprocess.run(["sha256sum", "-c", "audit/preserved_baseline.sha256"], cwd=ROOT, check=True)
    subprocess.run(["sha256sum", "-c", str(HERE / "manifests/input_manuscript.sha256")], cwd=ROOT, check=True)
    subprocess.run(["sha256sum", "-c", "baselines/DeltaCode_Original/source.sha256"], cwd=ROOT, check=True)
    index = load_index()
    return {"provenance": provenance(), "reconciled_clone_links": audit_edges(index),
            "fold_support": {str(seed): np.bincount(split_assignment(index, seed), minlength=3).tolist() for seed in SEEDS},
            "rows": len(index["sample_id"]), "groups": len(set(index["split_group_id"]))}


def audit_fusion():
    directory = ROOT / "results/extension_v2/full_fusion"
    recorded = json.loads((directory / "report_status.json").read_text())
    statuses = []
    for encoder, info in recorded.items():
        folder = directory / encoder
        pointer = json.loads((folder / "complete.json").read_text())
        assert pointer["pbs_job"] == info["pbs_job"] and len(pointer["folds"]) == 5
        for seed, checksum in pointer["folds"].items():
            marker = folder / seed / "complete.json"
            assert file_digest(marker) == checksum
            fold = json.loads(marker.read_text())
            for arm, pred_hash in fold["cells"].items():
                cell = json.loads(marker.with_name(arm + ".json").read_text())
                assert cell["identity"] == fold["identity"]
                assert pred_hash == cell["prediction_sha256"] == file_digest(ROOT / cell["prediction_path"])
                selected = next(t for t in cell["trials"] if t["params"] == cell["params"])
                statuses.append({"encoder": encoder, "arm": arm, "seed": seed,
                                 "cap_warning": bool(selected["warnings"]), "macro_f1": cell["metrics"]["macro_f1"]})
    assert len(statuses) == 100 and sum(x["cap_warning"] for x in statuses) == 70
    return statuses


def main():
    start = time.monotonic()
    identity = verify_ancestry()
    statuses = audit_fusion()
    write_table(OUT / "audited_fusion_cells.csv", statuses)
    known = ROOT / "audit/manuscript_result_verification.csv"
    assert len(records(known)) == 12 and all(x["status"] == "MATCH_AT_REPORTED_PRECISION" for x in records(known))
    authored = ROOT / "results/extension_v1"
    for source, target, key in (("behavioral.json", "authored_statistics.json", "behavior_sha256"),
                                ("authored_retrieval.json", "authored_statistics.json", "retrieval_sha256")):
        assert file_digest(authored / source) == json.loads((authored / target).read_text())[key]
    archive_manifest = ROOT / "artifacts/codenet_source_archive.sha256"
    checksum, archive = archive_manifest.read_text().split(maxsplit=1)
    archive_path = Path(archive.strip())
    archive_sha = file_digest(archive_path) if archive_path.is_file() else None
    manifests = {"historical": identity, "archive_sha256": archive_sha, "archive_recorded_sha256": checksum,
                 "archive_rediscovery": archive_sha == checksum,
                 "archive_distribution": "https://github.com/IBM/Project_CodeNet",
                 "archive_identity_limitation": "Local archive byte identity verified against recorded checksum; contents of historic external extraction were not recreated from scratch.",
                 "python": platform.python_version(),
                 "packages": {name: version(name) for name in ("numpy","scipy","scikit-learn","pyarrow","tree-sitter",
                              "tree-sitter-c","tree-sitter-cpp","tree-sitter-java","tree-sitter-python")},
                 "encoder_descriptions": {name: json.loads((HISTORICAL / f"{name}_256.json").read_text())
                                          for name in ("codebert","graphcodebert","unixcoder","codet5")},
                 "elapsed_seconds": time.monotonic()-start}
    atomic_json(HERE / "manifests/integrity.json", manifests)
    print(f"Verified 100 historical fusion prediction hashes and archive identity={archive_sha==checksum}", flush=True)


if __name__ == "__main__":
    main()
