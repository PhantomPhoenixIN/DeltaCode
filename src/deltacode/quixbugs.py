"""Static analysis of the full aligned algorithmic repair retrieval index."""
import argparse
from collections import Counter
import csv
from difflib import SequenceMatcher
import hashlib
import json
import math
from pathlib import Path
import re
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .pbs import ROOT
from .representation import represent, local_vector

REVISION = "4257f44b0ff1181dedaedee6a447e133219fcebf"
SOURCE = "https://github.com/jkoppel/QuixBugs"
LANGUAGES = {"python": ".py", "java": ".java"}
SCHEMA = pa.schema([
    (key, pa.bool_() if key in {"execution_available", "behavioral_witness_available"} else pa.string())
    for key in """
sample_id dataset_id dataset_version original_record_id program_before program_after
language_before language_after project_id problem_id bug_id author_group_id commit_id_before
commit_id_after timestamp_before timestamp_after generator_id repair_tool_id
change_category_original change_category_normalized label_type label_value label_provenance
label_confidence_category execution_available execution_result_before execution_result_after
compilation_result_before compilation_result_after test_suite_identifier
behavioral_witness_available source_hash_before source_hash_after normalized_hash_before
normalized_hash_after pair_hash duplicate_group_id split_group_id license source_url
""".split()
])


def sha(source):
    return hashlib.sha256(source.encode()).hexdigest()


def write_csv(path, rows):
    temp = path.with_suffix(".partial")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def load(repository):
    rows, unaligned = [], []
    originals = set()
    for language, extension in LANGUAGES.items():
        for path in (repository / f"{language}_programs").glob(f"*{extension}"):
            task = path.stem.casefold()
            originals.add((task, language))
            target = repository / f"correct_{language}_programs" / path.name
            if not target.is_file():
                unaligned.append({"sample_id": f"{task}/{language}", "reason": "no_corrected_file"})
                continue
            before, after = path.read_text(), target.read_text()
            hashes = [sha(before), sha(after)]
            record = {
                "sample_id": f"quixbugs/{task}/{language}", "dataset_id": "quixbugs",
                "dataset_version": REVISION, "original_record_id": path.name,
                "program_before": before, "program_after": after, "language_before": language,
                "language_after": language, "problem_id": task, "split_group_id": task,
                "label_type": "aligned_algorithm", "label_value": task,
                "label_provenance": "paired benchmark filenames",
                "label_confidence_category": "benchmark_alignment",
                "execution_available": False, "behavioral_witness_available": False,
                "source_hash_before": hashes[0], "source_hash_after": hashes[1],
                "pair_hash": sha("".join(hashes)), "license": "MIT",
                "source_url": f"{SOURCE}/tree/{REVISION}",
            }
            rows.append(record)
    return sorted(rows, key=lambda row: row["sample_id"]), unaligned


def edited_tokens(old, new):
    # Build the edit first so changed identifiers still contribute to edit size.
    result = Counter()
    for tag, i, j, k, l in SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        for side, tokens in (("old", old[i:j]), ("new", new[k:l])):
            result.update((side, "<identifier>" if re.fullmatch(r"[^\W\d]\w*", token) else token)
                          for token in tokens)
    return result


def cosine(a, b):
    denominator = math.sqrt(sum(v*v for v in a.values()) * sum(v*v for v in b.values()))
    return sum(value * b.get(key, 0) for key, value in a.items()) / denominator if denominator else 0.0


def run(path):
    repository = ROOT / "content/datasets/QuixBugs"
    head = (repository / ".git/shallow").read_text().strip()
    if head != REVISION:
        raise ValueError("QuixBugs pinned revision mismatch")
    rows, exclusions = load(repository)
    extracted = {}
    for row in rows:
        start = time.perf_counter()
        data = represent(row["program_before"], row["program_after"], row["language_before"])
        if data["available"]:
            extracted[row["sample_id"]] = (data, time.perf_counter() - start)
        else:
            exclusions.append({"sample_id": row["sample_id"], "reason": "parser_error"})
    complete = Counter(row["problem_id"] for row in rows if row["sample_id"] in extracted)
    eligible = [row for row in rows if row["sample_id"] in extracted and complete[row["problem_id"]] == 2]
    for row in rows:
        if row["sample_id"] in extracted and complete[row["problem_id"]] != 2:
            exclusions.append({"sample_id": row["sample_id"], "reason": "no_eligible_other_language"})
    seen = {}
    for row in eligible:
        for key in ("source_hash_before", "source_hash_after"):
            checksum = row[key]
            if seen.setdefault(checksum, row["problem_id"]) != row["problem_id"]:
                raise ValueError("Cross-task exact duplicate source in candidate index")
    path.mkdir(parents=True, exist_ok=True)
    temp = path / "samples.partial"
    pq.write_table(pa.Table.from_pylist(eligible, schema=SCHEMA), temp)
    temp.replace(path / "samples.parquet")
    write_csv(path / "exclusions.csv", exclusions)
    vectors = {}
    profile = []
    for row in eligible:
        key = row["sample_id"]
        data, latency = extracted[key]
        vectors[key] = {
            "local": local_vector(data["events"]),
            "signed": data["signed"],
            "absolute": {k: abs(v) for k, v in data["signed"].items()},
            "edited_tokens": edited_tokens(data["before_tokens"], data["after_tokens"]),
            "random": {},
        }
        profile.append({"sample_id": key, "seconds": latency, "language": row["language_before"]})
    rankings, summaries = [], []
    query_scores = {}
    for language in LANGUAGES:
        candidates = [row for row in eligible if row["language_before"] != language]
        queries = [row for row in eligible if row["language_before"] == language]
        for method in next(iter(vectors.values())):
            subset = []
            for query in queries:
                scores = [
                    cosine(vectors[query["sample_id"]][method], vectors[candidate["sample_id"]][method])
                    for candidate in candidates
                ]
                relevance = [candidate["problem_id"] == query["problem_id"] for candidate in candidates]
                relevant_score = scores[relevance.index(True)]
                first = 1 + sum(value > relevant_score for value in scores)
                last = sum(value >= relevant_score for value in scores)
                ranks = range(first, last + 1)
                rr = sum(1 / rank for rank in ranks) / len(ranks)
                query_scores.setdefault(query["problem_id"], {}).setdefault(method, []).append(rr)
                subset.append([rr] + [sum(rank <= k for rank in ranks) / len(ranks) for k in (1, 5, 10)])
                for candidate, score, relevant in zip(candidates, scores, relevance):
                    rankings.append({"query": query["sample_id"], "candidate": candidate["sample_id"],
                                     "method": method, "similarity": score, "relevant": relevant})
            averages = np.mean(subset, axis=0)
            summaries.append(dict(zip(("direction", "method", "queries", "mrr", "r1", "r5", "r10"),
                                      (language, method, len(queries), *averages))))
    differences = [np.mean(methods["local"]) - np.mean(methods["edited_tokens"])
                   for methods in query_scores.values()]
    rng = np.random.default_rng(42)
    boot = rng.choice(differences, (2000, len(differences)), replace=True).mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    write_csv(path / "scores.csv", rankings)
    write_csv(path / "metrics.csv", summaries)
    write_csv(path / "timing.csv", profile)
    write_csv(path / "paired_bootstrap.csv", [{"groups": len(differences), "delta_mrr": np.mean(differences),
                                               "lower_95": lo, "upper_95": hi, "replicates": len(boot)}])
    stats = {"revision": REVISION, "paired_files": len(rows), "parsed_pairs": len(extracted),
             "eligible": len(eligible), "tasks": len(query_scores), "excluded_files": len(exclusions)}
    print(json.dumps(stats), flush=True)
    (path / "statistics.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results/quixbugs")
    run(parser.parse_args().output)
