"""Sample and profile the authors' cleaned Python statement release."""
from collections import Counter, defaultdict
import gzip
import heapq
import io
import json
from textwrap import dedent
import zipfile

import pyarrow as pa
import pyarrow.parquet as pq

from .pbs import ROOT, atomic_json
from .quixbugs import SCHEMA, sha, write_csv
from .representation import local_vector, represent


def scan(archive):
    buckets = defaultdict(list)
    total = missing = 0
    with zipfile.ZipFile(archive) as release:
        shards = sorted(item for item in release.namelist() if
                        item.endswith((".jsonl", ".jsonl.gz", ".json", ".json.gz")))
        if not shards:
            raise ValueError("No JSON shards in the CTSSB archive")
        for name in shards:
            with release.open(name) as raw:
                stream = gzip.GzipFile(fileobj=raw) if name.endswith(".gz") else raw
                for line in stream:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    total += 1
                    project, before, after = (record.get(k) for k in ("project_url", "before", "after"))
                    if not project or not isinstance(before, str) or not isinstance(after, str):
                        missing += 1
                        continue
                    key = sha("|".join((project, record.get("commit_sha", ""),
                                        record.get("file_path", ""))))
                    bucket = buckets[project]
                    rank = -int(key, 16)
                    if len(bucket) < 20 or rank > bucket[0][0]:
                        item = (rank, total, {k: record.get(k) for k in
                                ("project_url", "before", "after", "commit_sha", "parent_sha", "sstub_pattern")})
                        if len(bucket) < 20:
                            heapq.heappush(bucket, item)
                        else:
                            heapq.heapreplace(bucket, item)
            print(f"{name} scanned={total}", flush=True)
    values = heapq.nlargest(5000, (item for bucket in buckets.values() for item in bucket))
    return values, {"scanned": total, "missing_source_or_project": missing,
                    "observed_projects": len(buckets)}


def run():
    archive = ROOT / "content/datasets/releases/ctssb_data_1M.zip"
    values, summary = scan(archive)
    rows, counts, frequencies, duplicates = [], Counter(), Counter(), Counter()
    for key, ordinal, record in values:
        before, after = dedent(record["before"]), dedent(record["after"])
        label = record["sstub_pattern"] or "unavailable"
        evidence = represent(before, after, "python")
        source_before, source_after = sha(before), sha(after)
        pair = sha(source_before + source_after)
        duplicates[pair] += 1
        counts[label, "selected"] += 1
        if not evidence["available"]:
            counts[label, "unavailable"] += 1
            continue
        counts[label, "parsed"] += 1
        frequencies.update((label, name) for name, count in local_vector(evidence["events"]).items() if count)
        rows.append(dict(sample_id=f"ctssb/{ordinal}", dataset_id="TSSB-3M",
                         dataset_version="zenodo:10217373/ctssb", original_record_id=str(ordinal),
                         program_before=before, program_after=after, language_before="python",
                         language_after="python", project_id=record["project_url"],
                         split_group_id=record["project_url"], change_category_original=label,
                         commit_id_before=record["parent_sha"], commit_id_after=record["commit_sha"],
                         label_type="mined_statement_edit_taxonomy", label_value=label,
                         label_confidence_category="weak_label", label_provenance="CTSSB sstub_pattern",
                         source_hash_before=source_before, source_hash_after=source_after, pair_hash=pair,
                         duplicate_group_id=pair, license="CC-BY-4.0",
                         source_url="https://zenodo.org/records/10217373"))
    path = ROOT / "results/tssb"
    path.mkdir(parents=True, exist_ok=True)
    temp = path / "samples.partial"
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), temp)
    temp.replace(path / "samples.parquet")
    write_csv(path / "categories.csv", [{"category": label, "availability": reason, "count": count}
                                       for (label, reason), count in sorted(counts.items())])
    write_csv(path / "observations.csv", [{"category": label, "feature": feature, "pairs": count}
                                         for (label, feature), count in sorted(frequencies.items())])
    summary.update(selected=len(values), parsed=len(rows),
                   selected_projects=len({record["project_url"] for _, _, record in values}),
                   exact_duplicate_records=sum(duplicates.values()) - len(duplicates))
    atomic_json(path / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    run()
