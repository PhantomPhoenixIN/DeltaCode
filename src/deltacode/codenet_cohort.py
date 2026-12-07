"""Build the frozen CodeNet cohort from resumable per-problem shards."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .codenet import Groups, LANG, SOURCE, STATUS, chronological, endpoint, masked_hash
from .pbs import ROOT, atomic_json
from .quixbugs import SCHEMA, sha
from .representation import represent, local_vector

CACHE = ROOT / "cache/codenet_confirmatory_v1"
OUT = ROOT / "results/codenet_confirmatory"
HASH_FIELDS = ("source_hash_before", "source_hash_after", "normalized_hash_before", "normalized_hash_after")
CLUSTER_LINE = re.compile(rb"/(p\d{5})/[^/]+/(s\d+)\.[^:]+:(.*)")


def extract(path):
    shard = CACHE / (path.stem + ".parquet")
    if shard.exists():
        pq.read_metadata(shard)
        return shard
    candidates = sorted(chronological(path), key=lambda pair: sha(
        pair[0]["submission_id"] + "/" + pair[1]["submission_id"]))
    attempts = Counter()
    rows = []
    for first, second in candidates:
        language = LANG[first["language"]]
        if {first["status"], second["status"]} - STATUS or attempts[language] >= 100:
            continue
        attempts[language] += 1
        try:
            before, after = endpoint(first).read_text(), endpoint(second).read_text()
        except (OSError, UnicodeError):
            continue
        if max(len(before), len(after)) > 20_000:
            continue
        result = represent(before, after, language)
        if not result["available"]:
            continue
        old, new = sha(before), sha(after)
        old_tokens, new_tokens = result["before_tokens"], result["after_tokens"]
        name = first["submission_id"] + "/" + second["submission_id"]
        rows.append(dict(sample_id=name, original_record_id=name,
                         dataset_id="codenet", problem_id=path.stem, language_before=language,
                         language_after=language, language=language, program_before=before, program_after=after,
                         author_group_id=first["user_id"], timestamp_before=first["date"], timestamp_after=second["date"],
                         source_hash_before=old, source_hash_after=new,
                         normalized_hash_before=masked_hash(old_tokens), normalized_hash_after=masked_hash(new_tokens),
                         pair_hash=sha(old+new), label_type="judge_transition",
                         label_value=first["status"].replace("Compilation Error", "Compile Error") + " -> " +
                                     second["status"].replace("Compilation Error", "Compile Error"),
                         label_provenance="CodeNet submission metadata",
                         label_confidence_category="observed_judge_status",
                         source_url="https://github.com/IBM/Project_CodeNet",
                         vector=list(result["signed"].values()) + list(result["relative"].values()) +
                                list(local_vector(result["events"]).values()),
                         lengths=[len(old_tokens), len(new_tokens), len(new_tokens)-len(old_tokens)]))
    schema = SCHEMA.append(pa.field("vector", pa.list_(pa.float32(), 180))).append(
        pa.field("lengths", pa.list_(pa.int32(), 3)))
    tmp = shard.with_suffix(".partial")
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), tmp)
    tmp.replace(shard)
    return shard


def duplicate_components(groups, ids):
    source = SOURCE / "derived/duplicates"
    for line in (source / "identical_problem_clusters").read_text().splitlines():
        members = line.split(",")
        for member in members[1:]:
            groups.union(members[0], member)
    for language in LANG:
        head = None
        with (source / language / f"Project_CodeNet-{language}.clusters").open("rb") as stream:
            for line in stream:
                match = CLUSTER_LINE.search(line.rstrip())
                if not match:
                    if not line.strip():
                        head = None
                    continue
                problem, sid, remainder = match.groups()
                key = ids.get(sid.decode())
                if not remainder.strip():
                    head = "cluster:" + sid.decode()
                if head is not None and key is not None:
                    groups.union(head, key)


def run():
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    metadata = sorted((SOURCE / "metadata").glob("p[0-9]*.csv"), key=lambda p: sha(p.stem))
    development = {p.stem for p in metadata[:30]}
    pilot = ROOT / "results/codenet_pilot/samples.parquet"
    pilot_rows = pq.read_table(pilot, columns=["sample_id", "problem_id", *HASH_FIELDS]).to_pylist()
    threads = max(1, min(int(os.getenv("OMP_NUM_THREADS", "1")), 12))
    with ProcessPoolExecutor(max_workers=threads) as pool:
        shards = []
        for index, shard in enumerate(pool.map(extract, metadata[30:], chunksize=3)):
            shards.append(shard)
            if index % 250 == 0:
                print(f"shards={index + 1}/{len(metadata)-30}", flush=True)
    groups = Groups()
    endpoints, ids = {}, {}
    records = []
    keys = ["sample_id", "problem_id", *HASH_FIELDS]
    for shard in shards:
        for offset, row in enumerate(pq.read_table(shard, columns=keys).to_pylist()):
            records.append((sha(row["sample_id"]), shard, offset, row))
    for row in pilot_rows + [entry[-1] for entry in records]:
        problem = row["problem_id"]
        for name in row["sample_id"].split("/"):
            ids[name] = problem
        for key in HASH_FIELDS:
            checksum = row[key]
            groups.union(problem, endpoints.setdefault(checksum, problem))
    duplicate_components(groups, ids)
    excluded = {groups.find(p) for p in development}
    selected = {}
    seen = set()
    duplicates = 0
    for _, shard, offset, row in sorted(records):
        group = groups.find(row["problem_id"])
        if group in excluded:
            continue
        pair = tuple(sorted(row[key] for key in HASH_FIELDS[:2]))
        if pair in seen:
            duplicates += 1
            continue
        seen.add(pair)
        selected.setdefault(shard, []).append((offset, group))
        if len(seen) == 200_000:
            break
    temporary = OUT / "cohort.partial"
    if not selected:
        raise ValueError("No eligible non-development cohort")
    with pq.ParquetWriter(temporary, pq.read_schema(next(iter(selected)))) as writer:
        for shard, indexes in sorted(selected.items()):
            table = pq.read_table(shard).take([i for i, _ in indexes])
            index = table.schema.get_field_index("split_group_id")
            writer.write_table(table.set_column(index, "split_group_id", pa.array([g for _, g in indexes])))
    temporary.replace(OUT / "cohort.parquet")
    summary = {"eligible": len(seen), "examined_parseable": len(records), "problems_scanned": len(shards),
               "groups": len({g for values in selected.values() for _, g in values}), "duplicates_dropped": duplicates}
    atomic_json(OUT / "cohort.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    run()
