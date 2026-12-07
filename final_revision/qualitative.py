"""Deterministically select positive, adverse, and unresolved evidence cases."""

from collections import defaultdict
import csv
import json

import numpy as np
import pyarrow.parquet as pq

from common import DATASET, OUT, ROOT
from deltacode.extension_v1.collisions import group_rows
from deltacode.extension_v1.design import matrices
from deltacode.extension_v1.features import RELATIONAL, extract
from deltacode.pbs import atomic_json


def run():
    index, designs=matrices()
    base=group_rows(designs["legacy_full"])
    enhanced=group_rows(designs["legacy_relational"])
    members=defaultdict(list)
    for k, g in enumerate(base): members[g].append(k)
    rng=np.random.default_rng(707)
    pair_cases={"resolved_collision":[],"unresolved_collision":[]}
    for group in rng.permutation(np.unique(base)):
        peers=members[group]
        before=peers[0]
        for after in peers[1:]:
            if index["label_value"][before]==index["label_value"][after]:
                continue
            kind="resolved_collision" if enhanced[before]!=enhanced[after] else "unresolved_collision"
            if len(pair_cases[kind])<5:
                pair_cases[kind].append([before,after])
            if all(len(v)==5 for v in pair_cases.values()): break
        if all(len(v)==5 for v in pair_cases.values()): break
    val=OUT/"prediction"/"42"
    a,b=(pq.read_table(val/f"code-{x}.parquet").to_pydict() for x in ("original","relational"))
    if a["row"]!=b["row"] or a["sample_id"]!=b["sample_id"]:
        raise ValueError("Unaligned qualitative predictions")
    old_lexical=ROOT/"results/codenet_confirmatory_v2/lexical/42_signed_tfidf.csv"
    with old_lexical.open() as stream:
        lex={row["sample_id"]:int(row["predicted"]) for row in csv.DictReader(stream)}
    neural=ROOT/"results/extension_v2/full_fusion/graphcodebert/42/neural.parquet"
    frozen=pq.read_table(neural,columns=["sample_id","predicted"]).to_pydict()
    enc=dict(zip(frozen["sample_id"],frozen["predicted"]))
    singles={"relational_harms":[],"lexical_disagreement":[],"encoder_disagreement":[]}
    predictions={}
    for i in rng.permutation(len(a["row"])):
        row=a["row"][i]
        true,old,new=a["actual"][i],a["predicted"][i],b["predicted"][i]
        sample=a["sample_id"][i]
        alternatives={"relational_harms":old==true and new!=true,
                      "lexical_disagreement":lex.get(sample)!=new and sample in lex,
                      "encoder_disagreement":enc.get(sample)!=new and sample in enc}
        for name, selected in alternatives.items():
            if selected and len(singles[name])<5:
                singles[name].append(row)
                predictions[row]={"actual":true,"original":old,"relational":new,
                                  "archived_edited_tokens":lex.get(sample),"archived_frozen_graphcodebert":enc.get(sample)}
    selected={p for v in pair_cases.values() for pair in v for p in pair} | {p for v in singles.values() for p in v}
    records={}
    offset=0
    for batch in pq.ParquetFile(DATASET).iter_batches(batch_size=3000,
            columns=["sample_id","program_before","program_after","language_before","label_value"]):
        keys=[i for i in range(len(batch)) if offset+i in selected]
        for i, row in zip(keys,batch.take(keys).to_pylist() if keys else []):
            evidence=extract(row["program_before"],row["program_after"],row["language_before"],include_events=True)
            row["relational_flags"]={name:int(value) for name,value in zip(RELATIONAL,evidence["relational"]) if value}
            row["events"]=evidence["events"]
            row["prediction"]=predictions.get(i+offset)
            records[i+offset]=row
        offset+=len(batch)
    samples={name:[[records[row] for row in pair] for pair in cases] for name,cases in pair_cases.items()}
    samples.update({name:[records[row] for row in cases] for name,cases in singles.items()})
    authored_file=OUT/"behavior_fixtures.json"
    if authored_file.exists():
        authored=json.loads(authored_file.read_text())["rows"]
        rows={r["template"]:r for r in authored if r["changed"] and not any(r["features"]["legacy"])}
        samples["witness_with_zero_original"]=[rows[key] for key in sorted(rows)[:5]]
    atomic_json(OUT/"qualitative_casebook.json", {"cases":samples,"seed":707,
                 "notes":"Collision groups use exact serialized static vectors and recorded judge labels. Disagreements are descriptive. Authored witnesses are the only cases with behavioral labels."})


if __name__=="__main__":
    run()
