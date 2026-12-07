"""Outcome-blind expanded candidate inventory and approximate clone checks."""

from collections import Counter, defaultdict
import hashlib
import heapq
from pathlib import Path
import re
import time
import zlib

import numpy as np
import pyarrow.parquet as pq

from common import DATASET, OUT, ROOT, write_table
from confirmatory_inventory import publishers_groups
from deltacode.codenet_cohort import CACHE, HASH_FIELDS
from deltacode.pbs import atomic_json, file_digest

TOKEN = re.compile(r"\w+|[^\w\s]")
IDENT = re.compile(r"[A-Za-z_]\w*\Z")


def shingle(text):
    tokens = TOKEN.findall(text)
    if len(tokens)<40:
        return None
    masked = ["<id>" if IDENT.fullmatch(word) else word for word in tokens]
    return frozenset(zlib.crc32("\0".join(gram).encode()) for gram in
                    zip(masked,masked[1:],masked[2:],masked[3:],masked[4:]))


def main():
    start=time.monotonic()
    groups,_=publishers_groups()
    closed=set()
    endpoint={name:set() for name in ("source","normalized")}
    authors=set()
    historical=[DATASET,ROOT/"results/codenet_pilot/samples.parquet",
                ROOT/"results/codenet_confirmatory/cohort.parquet"]
    for path in historical:
        table=pq.read_table(path,columns=["problem_id","author_group_id",*HASH_FIELDS])
        closed.update(groups.find(p) for p in table["problem_id"].to_pylist())
        authors.update(table["author_group_id"].to_pylist())
        for key in endpoint:
            for side in ("before","after"):
                endpoint[key].update(table[f"{key}_hash_{side}"].to_pylist())
    domains={path.stem for path in CACHE.glob("p*.parquet") if groups.find(path.stem) not in closed}
    columns=["sample_id","problem_id","author_group_id","language_before","program_before","program_after",*HASH_FIELDS]
    candidates=[]
    used=set()
    excluded=Counter()
    for problem in sorted(domains):
        path=CACHE/f"{problem}.parquet"
        for item in pq.read_table(path,columns=columns).to_pylist():
            pair=tuple(sorted((item["source_hash_before"],item["source_hash_after"])))
            if any(item[f"{key}_hash_{side}"] in endpoint[key] for key in endpoint for side in ("before","after")):
                excluded["raw_or_normalized_endpoint"]+=1
                continue
            if pair in used:
                excluded["duplicate_pair"]+=1
                continue
            used.add(pair)
            candidates.append(item)
    print(f"Candidate pairs before approximate screen: {len(candidates)}",flush=True)
    candidate_bins=defaultdict(list)
    candidate_grams={}
    for i,item in enumerate(candidates):
        for side in ("before","after"):
            key=(i,side)
            grams=shingle(item[f"program_{side}"])
            if not grams:
                continue
            candidate_grams[key]=grams
            for value in heapq.nsmallest(12,grams):
                candidate_bins[item["language_before"],value].append(key)
    capped={key for key,values in candidate_bins.items() if len(values)>24}
    removed=set()
    seen=set()
    compared=0
    flagged_edges=0
    for path in (DATASET, historical[1]):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1024,columns=[
                "language_before","program_before","program_after","source_hash_before","source_hash_after"]):
            for row in batch.to_pylist():
                for side in ("before","after"):
                    key=row[f"source_hash_{side}"]
                    if key in seen:
                        continue
                    seen.add(key)
                    grams=shingle(row[f"program_{side}"])
                    if not grams:
                        continue
                    candidates_by_hash=Counter(hit for value in heapq.nsmallest(12,grams)
                        if (row["language_before"],value) not in capped
                        for hit in candidate_bins.get((row["language_before"],value),()))
                    for (i,candidate_side),count in candidates_by_hash.items():
                        if i in removed or count<2:
                            continue
                        other=candidate_grams[i,candidate_side]
                        if min(len(other),len(grams)) < .9*max(len(other),len(grams)):
                            continue
                        compared+=1
                        overlap=len(other & grams)
                        if overlap/(len(grams)+len(other)-overlap)>=.9:
                            removed.add(i)
                            flagged_edges+=1
    eligible=[]
    for i,item in enumerate(candidates):
        if i in removed:
            continue
        eligible.append({"sample_id":item["sample_id"],"source_file":f"{item['problem_id']}.parquet",
                         "problem":item["problem_id"],"clone_component":groups.find(item["problem_id"]),
                         "language":item["language_before"],"author_seen":item["author_group_id"] in authors,
                         "before_hash":item["source_hash_before"],"after_hash":item["source_hash_after"]})
    if eligible:
        write_table(OUT/"confirmatory_screen_keys.csv",eligible)
    atomic_json(OUT/"confirmatory_screen.json",{"rows":len(eligible),"candidate_rows":len(candidates),
               "components":len({row["clone_component"] for row in eligible}),
               "unseen_author_rows":sum(not row["author_seen"] for row in eligible),
               "historical_endpoints_screened":len(seen),"near_clone_comparisons":compared,
               "near_clone_candidate_rows_removed":len(removed),"flagged_edges":flagged_edges,
               "bucket_caps":len(capped),"other_exclusions":dict(excluded),
               "candidate_verdicts_read":0,"seconds":time.monotonic()-start})
    print(f"Surviving source-only keys: {len(eligible)}",flush=True)


if __name__=="__main__":
    main()
