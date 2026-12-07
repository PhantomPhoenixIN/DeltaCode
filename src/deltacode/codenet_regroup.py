"""Rebuild a distinct cohort with independently discovered clone edges."""
import csv
from collections import Counter
import json
from concurrent.futures import ProcessPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq

from .codenet import Groups, SEEDS
from .codenet_cohort import OUT
from .pbs import atomic_json

REVISED = OUT.with_name("codenet_confirmatory_v2")


def build():
    report = json.loads((OUT / "duplicate_audit/summary.json").read_text())
    if not report["crossgroup_pairs"]:
        return False
    raw = pq.ParquetFile(OUT / "cohort.parquet")
    vertices = raw.read(columns=["split_group_id", "language_before"]).to_pydict()
    graph = Groups()
    with (OUT / "duplicate_audit/candidates.csv").open() as stream:
        for row in csv.DictReader(stream):
            graph.union(row["group"], row["other_group"])
    components = [graph.find(key) for key in vertices["split_group_id"]]
    sizes = Counter(components)
    withheld = {key for key, size in sizes.items() if size > .10 * len(components)}
    REVISED.mkdir(exist_ok=True)
    with pq.ParquetWriter(REVISED / "cohort.partial", raw.schema_arrow) as writer:
        start = 0
        for batch in raw.iter_batches():
            table = pa.Table.from_batches([batch])
            decided = components[start:start+len(table)]
            start += len(table)
            index = table.schema.get_field_index("split_group_id")
            keep = [i for i, key in enumerate(decided) if key not in withheld]
            table = table.set_column(index, "split_group_id", pa.array(decided))
            writer.write_table(table.take(keep))
    (REVISED / "cohort.partial").replace(REVISED / "cohort.parquet")
    atomic_json(REVISED / "cohort.json", {
        "eligible": len(components)-sum(sizes[key] for key in withheld),
        "groups": len(sizes)-len(withheld), "merged_clone_edges": report["crossgroup_pairs"],
        "withheld_giant_components": len(withheld), "prior_version": "codenet_confirmatory",
        "v1_status": "INVALIDATED",
    })
    return True


def run():
    if not build():
        return
    from . import codenet_confirm
    codenet_confirm.OUT = REVISED
    import os
    if not (REVISED / "evaluation.json").is_file():
        with ProcessPoolExecutor(max_workers=min(2, int(os.getenv("OMP_NUM_THREADS", "1")))) as pool:
            list(pool.map(codenet_confirm.run_seed, SEEDS))
        atomic_json(REVISED / "evaluation.json", {"seeds": SEEDS, "classes": codenet_confirm.CLASSES})


if __name__ == "__main__":
    run()
