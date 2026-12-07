"""Select aligned retrieval successes and failures using fixed rank criteria."""
from collections import defaultdict
import csv
from dataclasses import asdict
from difflib import unified_diff

import pyarrow.parquet as pq

from deltacode.pbs import ROOT, atomic_json
from deltacode.quixbugs import write_csv
from deltacode.representation import represent


def run():
    path = ROOT / "results/quixbugs"
    with (path / "scores.csv").open(newline="") as stream:
        scores = defaultdict(list)
        for row in csv.DictReader(stream):
            if row["method"] == "local":
                scores[row["query"]].append(row)
    source = {row["sample_id"]: row for row in pq.read_table(path / "samples.parquet").to_pylist()}
    all_cases, index = [], []
    for language in ("python", "java"):
        ranked = []
        for query, candidates in scores.items():
            if not query.endswith("/" + language):
                continue
            relevant, = [r for r in candidates if r["relevant"] == "True"]
            score = float(relevant["similarity"])
            lo = 1 + sum(float(r["similarity"]) > score for r in candidates)
            hi = sum(float(r["similarity"]) >= score for r in candidates)
            rr = sum(1 / rank for rank in range(lo, hi + 1)) / (hi - lo + 1)
            ranked.append((rr, query, relevant["candidate"], lo, hi))
        for label, selected in (("highest_expected_rr", max(ranked)),
                                ("lowest_expected_rr", min(ranked))):
            rr, query, target, lo, hi = selected
            entry = {"selection": label, "language": language, "query": query, "target": target,
                     "rank_min": lo, "rank_max": hi, "expected_rr": rr}
            index.append(entry)
            changes = []
            for key in (query, target):
                row = source[key]
                before, after = row["program_before"], row["program_after"]
                result = represent(before, after, row["language_before"])
                changes.append({"sample_id": key, "before": before, "after": after,
                                "diff": "".join(unified_diff(before.splitlines(keepends=True),
                                                              after.splitlines(keepends=True))),
                                "signed_deltas": {k: v for k, v in result["signed"].items() if v},
                                "events": [{**event, "old": [asdict(item) for item in event["old"]],
                                            "new": [asdict(item) for item in event["new"]]}
                                           for event in result["events"]],
                                "unsupported": ["resolved operand roles", "verified execution outcomes"]})
            all_cases.append({**entry, "changes": changes})
    write_csv(path / "qualitative_index.csv", index)
    atomic_json(path / "qualitative_cases.json", all_cases)


if __name__ == "__main__":
    run()
