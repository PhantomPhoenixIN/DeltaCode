"""Independent residual clone screen across retained problem components."""
from collections import defaultdict
from functools import lru_cache
import heapq
import re
import zlib

import pyarrow.parquet as pq

from .codenet_cohort import OUT
from .pbs import atomic_json
from .quixbugs import write_csv

TOKEN = re.compile(r"\w+|[^\w\s]")


def shingles(text):
    tokens = TOKEN.findall(text)
    if len(tokens) < 40:
        return set()
    return set(zip(tokens, tokens[1:], tokens[2:], tokens[3:], tokens[4:]))


def audit():
    source = pq.ParquetFile(OUT / "cohort.parquet")
    seen = set()
    peers = defaultdict(list)
    overflow = set()
    edges = []
    output = OUT / "duplicate_audit"
    output.mkdir(exist_ok=True)
    items = []

    @lru_cache(maxsize=2048)
    def cached(index):
        return shingles(items[index][2])

    columns = ["split_group_id", "language_before", "program_before", "program_after",
               "source_hash_before", "source_hash_after"]
    for part in source.iter_batches(columns=columns):
        for row in part.to_pylist():
            group, language = row["split_group_id"], row["language_before"]
            for side in ("before", "after"):
                checksum = row[f"source_hash_{side}"]
                if checksum in seen:
                    continue
                seen.add(checksum)
                text = row[f"program_{side}"]
                grams = shingles(text)
                if not grams:
                    continue
                hashes = heapq.nsmallest(16, (zlib.crc32("\0".join(gram).encode()) for gram in grams))
                nearby = set(candidate for value in hashes for candidate in peers[language, value])
                for candidate in sorted(nearby):
                    other_hash, other_group, _ = items[candidate]
                    if group == other_group:
                        continue
                    other = cached(candidate)
                    if min(len(other), len(grams)) < .9 * max(len(other), len(grams)):
                        continue
                    intersect = len(grams & other)
                    score = intersect / (len(grams)+len(other)-intersect)
                    if score >= .9:
                        edges.append(dict(source_hash=checksum, other_hash=other_hash, group=group,
                                          other_group=other_group, language=language, jaccard=score))
                for value in hashes:
                    key = language, value
                    if len(peers[key]) < 12:
                        peers[key].append(len(items))
                    else:
                        overflow.add(key)
                items.append((checksum, group, text))
        print(f"unique_endpoints={len(seen)} flags={len(edges)}", flush=True)
    if edges:
        write_csv(output / "candidates.csv", edges)
    atomic_json(output / "summary.json", {"unique_endpoints": len(seen), "shingled_endpoints": len(items),
                                          "crossgroup_pairs": len(edges), "capped_buckets": len(overflow)})


if __name__ == "__main__":
    audit()
