"""Profile the original and extended CPU paths on the same saved source pairs."""

from collections import defaultdict
import json
import os
import platform
import time

import numpy as np
import pyarrow.parquet as pq

from common import DATASET, OUT, resource_peak_mb, write_table
from deltacode.extension_v1.cohort import HISTORICAL
from deltacode.extension_v1.features import extract
from deltacode.pbs import atomic_json, file_digest
from deltacode.representation import local_vector, represent


def measured(method, row):
    legacy = represent(row["program_before"], row["program_after"], row["language_before"])
    if not legacy["available"]:
        raise ValueError("Unexpected parser failure")
    local_vector(legacy["events"])
    if method == "original":
        return 180
    result = extract(row["program_before"], row["program_after"], row["language_before"])
    if not result["available"]:
        raise ValueError("Unexpected extended parser failure")
    # All cumulative levels use the same fused feature extractor.
    return 200 if method == "relational" else 341


def main():
    timing_path = HISTORICAL / "efficiency/static.json"
    baseline = json.loads(timing_path.read_text())
    keys = {row["id"] for row in baseline["rows"]}
    source = {}
    for batch in pq.ParquetFile(DATASET).iter_batches(batch_size=8192, columns=[
            "sample_id","program_before","program_after","language_before","lengths"]):
        ids=batch.column(0).to_pylist()
        recovered={row["sample_id"]:row for row in batch.take([i for i,key in enumerate(ids) if key in keys]).to_pylist()}
        source.update(recovered)
    if set(source)!=keys:
        raise ValueError("Archived timing sample is not covered by the frozen cohort")
    rows=[]
    cold={}
    for arm in ("original","relational","l5"):
        first=next(iter(source.values()))
        start=time.perf_counter_ns()
        measured(arm,first)
        cold[arm]=(time.perf_counter_ns()-start)/1e6
        for key in sorted(keys):
            data=source[key]
            repeat=[]
            for _ in range(2):
                start=time.perf_counter_ns()
                dim=measured(arm,data)
                repeat.append((time.perf_counter_ns()-start)/1e6)
            rows.append({"pair":key,"arm":arm,"language":data["language_before"],
                         "total_tokens":sum(data["lengths"][:2]),"dimensions":dim,
                         "mid_ms":float(np.median(repeat))})
    write_table(OUT/"efficiency_pairs.csv",rows)
    groups=defaultdict(list)
    boundaries=np.quantile([sum(row["lengths"][:2]) for row in source.values()],[1/3,2/3])
    for row in rows:
        stratum=("short","medium","long")[int(np.digitize(row["total_tokens"],boundaries))]
        for group in ("all",stratum):
            groups[(row["arm"],group,row["dimensions"])].append(row["mid_ms"])
    summary=[{"method":method,"length_stratum":stratum,"pairs":len(values),"mean_ms":float(np.mean(values)),
              "median_ms":float(np.median(values)),"p95_ms":float(np.quantile(values,.95)),
              "p99_ms":float(np.quantile(values,.99)),"float32_bytes":int(dimension*4)}
             for (method,stratum,dimension),values in sorted(groups.items())]
    write_table(OUT/"efficiency_cpu_summary.csv",summary)
    atomic_json(OUT/"efficiency_manifest.json",{"machine":platform.node(),"pbs_job":os.getenv("PBS_JOBID"),
        "processor":platform.processor(),"pair_sample_sha256":file_digest(timing_path),"warm_repeats":2,
        "first_measured_call_ms":cold,"peak_process_rss_mib":resource_peak_mb(),
        "timing_scope":"single-worker extraction per source pair including both parser passes; all extension levels share this extractor",
        "pair_token_terciles":boundaries.tolist()})


if __name__=="__main__":
    main()
