"""Check potentially untouched CodeNet candidate coverage without reading candidate verdicts."""

import re
import time

import pyarrow.parquet as pq

from common import ROOT, OUT, write_table
from deltacode.codenet import Groups, LANG, SOURCE
from deltacode.codenet_cohort import CACHE, HASH_FIELDS
from deltacode.pbs import atomic_json, file_digest


def publishers_groups():
    groups = Groups()
    publisher = SOURCE / "derived/duplicates"
    for line in (publisher / "identical_problem_clusters").read_text().splitlines():
        fields = line.split(",")
        for problem in fields[1:]:
            groups.union(fields[0], problem)
    count = 0
    for language in LANG:
        graph = publisher / language / f"Project_CodeNet-{language}.graph"
        for line in graph.read_text().splitlines():
            problems = re.findall(r"p[0-9]{5}", line)
            if not problems:
                continue
            for problem in problems[1:]:
                groups.union(problems[0], problem)
                count += int(problems[0] != problem)
    return groups, count


def main():
    start = time.monotonic()
    groups, edges = publishers_groups()
    inputs = [ROOT / "results/codenet_pilot/samples.parquet",
              ROOT / "results/codenet_confirmatory/cohort.parquet",
              ROOT / "results/codenet_confirmatory_v2/cohort.parquet"]
    problems, sample_ids, authors, endpoint_hashes = set(), set(), set(), set()
    for path in inputs:
        table = pq.read_table(path, columns=["sample_id", "problem_id", "author_group_id", *HASH_FIELDS])
        problems.update(table["problem_id"].to_pylist())
        sample_ids.update(table["sample_id"].to_pylist())
        authors.update(table["author_group_id"].to_pylist())
        for key in HASH_FIELDS:
            endpoint_hashes.update(table[key].to_pylist())
    forbidden = {groups.find(key) for key in problems}
    rows = []
    matches = set()
    counts = dict(unused_problems=0, after_publisher_screen=0, total_rows_after_publisher_screen=0,
                  exact_or_normalized_overlap=0, known_author_overlap=0, duplicate_pairs=0)
    for path in sorted(CACHE.glob("p*.parquet")):
        key = path.stem
        if key in problems:
            continue
        counts["unused_problems"] += 1
        parent = groups.find(key)
        if parent in forbidden:
            continue
        counts["after_publisher_screen"] += 1
        values = pq.read_table(path, columns=["sample_id", "author_group_id", "language_before", *HASH_FIELDS])
        for row in values.to_pylist():
            counts["total_rows_after_publisher_screen"] += 1
            if row["sample_id"] in sample_ids or any(row[key] in endpoint_hashes for key in HASH_FIELDS):
                counts["exact_or_normalized_overlap"] += 1
                continue
            if row["author_group_id"] in authors:
                counts["known_author_overlap"] += 1
                continue
            pair = tuple(sorted([row["source_hash_before"], row["source_hash_after"]]))
            if pair in matches:
                counts["duplicate_pairs"] += 1
                continue
            matches.add(pair)
            rows.append({"sample_id": row["sample_id"], "problem": key, "component": parent,
                         "language": row["language_before"]})
    if rows:
        write_table(OUT / "confirmatory_candidate_keys.csv", rows)
    summary = {"counts": counts, "retained_rows": len(rows),
               "retained_problem_components": len({row["component"] for row in rows}),
               "publisher_graph_edges_seen": edges, "previously_used_problems": len(problems),
               "historical_inputs": {str(path.relative_to(ROOT)):file_digest(path) for path in inputs},
               "candidate_verdict_columns_read": 0,
               "status": "inventory only; residual near-clone screening and complete historical coverage needed",
               "elapsed_seconds": time.monotonic() - start}
    atomic_json(OUT / "confirmatory_inventory.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
