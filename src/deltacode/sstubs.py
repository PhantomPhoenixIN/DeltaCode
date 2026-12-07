"""Descriptive recovery of parser evidence from released Java fragments."""
from collections import Counter
import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq

from .pbs import ROOT, atomic_json
from .quixbugs import SCHEMA, sha, write_csv
from .representation import represent, local_vector


def envelope(fragment):
    return "class Fragment { void probe() {\n" + fragment + "\n} }"


def run():
    source = ROOT / "content/datasets/releases/sstubs"
    payload = source.read_bytes()
    if hashlib.md5(payload).hexdigest() != "85dd5e46017a4c46e27b02918d46a36f":
        raise ValueError("ManySStuBs4J release checksum mismatch")
    rows, frequencies, categories = [], Counter(), Counter()
    duplicates = Counter()
    for index, record in enumerate(json.loads(payload)):
        before = record["sourceBeforeFix"]
        after = record["sourceAfterFix"]
        label = record["bugType"]
        project = record["projectName"]
        pair_hash = sha(sha(before) + sha(after))
        duplicates[pair_hash] += 1
        categories[label, "released"] += 1
        result = represent(envelope(before), envelope(after), "java")
        if not result["available"]:
            categories[label, "unavailable"] += 1
            continue
        counts = local_vector(result["events"])
        categories[label, "parsed"] += 1
        for name, count in counts.items():
            if count:
                frequencies[label, name] += 1
        rows.append(dict(sample_id=f"sstubs/{index}", dataset_id="ManySStuBs4J",
                         dataset_version="zenodo:3653444", original_record_id=str(index),
                         program_before=before, program_after=after, language_before="java",
                         language_after="java", project_id=project, split_group_id=project,
                         commit_id_before=record["fixCommitParentSHA1"],
                         commit_id_after=record["fixCommitSHA1"], change_category_original=label,
                         label_type="mined_statement_edit_taxonomy", label_value=label,
                         label_confidence_category="weak_label",
                         label_provenance="ManySStuBs4J bugType field",
                         source_hash_before=sha(before), source_hash_after=sha(after),
                         pair_hash=pair_hash, duplicate_group_id=pair_hash, license="CC-BY-4.0",
                         source_url="https://zenodo.org/records/3653444"))
    path = ROOT / "results/sstubs"
    path.mkdir(parents=True, exist_ok=True)
    temp = path / "samples.partial"
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), temp)
    temp.replace(path / "samples.parquet")
    write_csv(path / "categories.csv", [{"category": label, "availability": reason, "count": count}
                                       for (label, reason), count in sorted(categories.items())])
    write_csv(path / "observations.csv", [{"category": label, "feature": feature, "pairs": count}
                                         for (label, feature), count in sorted(frequencies.items())])
    summary = {"release_records": sum(duplicates.values()), "parsed_fragments": len(rows),
               "exact_duplicate_records": sum(duplicates.values()) - len(duplicates),
               "projects_among_parsed": len({row["project_id"] for row in rows})}
    atomic_json(path / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    run()
