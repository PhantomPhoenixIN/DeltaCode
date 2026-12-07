"""Prepare blinded review material and independently specified syntactic probes."""

from collections import Counter
import json

import numpy as np
import pyarrow.parquet as pq

from common import DATASET, HERE, OUT, write_table
from deltacode.extension_v1.design import matrices
from deltacode.extension_v1.features import RELATIONAL, extract
from deltacode.pbs import atomic_json, file_digest

SEED = 560122
SAMPLE_SIZE = 500
PROBES = (
    ("operand_swap", "return x-y", "return y-x", "ordered_subtraction_or_comparison_swap", True),
    ("operator_replace", "return x-y", "return x+y", "operator_substitution", True),
    ("threshold", "return x < 7", "return x < 8", "numeric_threshold_change", True),
    ("argument_swap", "return g(x,y)", "return g(y,x)", "argument_swap", True),
    ("assignment_target", "a=x\nreturn a", "b=x\nreturn a", "assignment_target_change", True),
    ("assignment_source", "a=x\nreturn a", "a=y\nreturn a", "assignment_source_change", True),
    ("index_change", "return a[0]", "return a[1]", "index_change", True),
    ("insert_shift", "a=x-y\nreturn a", "unused=0\na=x-y\nreturn a", "operator_substitution", False),
    ("insert_shift_two", "a=x-y\nb=x+y\nreturn a+b", "unused=0\na=x-y\nb=x+y\nreturn a+b",
     "operator_substitution", False),
    ("move_shift", "a=x-y\nb=x+y\nreturn a+b", "b=x+y\na=x-y\nreturn a+b",
     "operator_substitution", False),
    ("rename", "a=x-y\nreturn a", "b=x-y\nreturn b", "operator_substitution", False),
    ("parentheses", "return x-y", "return (x-y)", "operand_swap", False),
    ("mixed", "a=x-y\nreturn a", "a=y-x\nunused=0\nreturn a",
     "ordered_subtraction_or_comparison_swap", True),
)


def natural_sample():
    index, features = matrices()
    meta = pq.read_table(DATASET, columns=["sample_id", "language_before", "label_value"]).to_pydict()
    if meta["sample_id"] != index["sample_id"]:
        raise ValueError("Annotation metadata order mismatch")
    role = features["legacy_relational"][:, -len(RELATIONAL):] > 0
    edit = features["l0"]
    categories = np.where(role.any(axis=1), np.argmax(role, axis=1), len(RELATIONAL))
    edit_size = np.digitize(edit[:, 3], [5,17,65])
    structural_proxy = np.digitize(np.abs(features["raw_ast"]).sum(axis=1), [8,32,128])
    operation = ((edit[:, 0] > 0).astype(int) + 2 * (edit[:, 1] > 0))
    multiline = (edit[:, 4] + edit[:, 5]) >= 3
    strata = [meta["language_before"], meta["label_value"], edit_size, categories, structural_proxy, operation, multiline]
    probability = np.ones(len(role))
    for values in strata:
        counts = Counter(values)
        probability *= np.array([counts[value] for value in values], dtype=float)**-.25
    archive = HERE.parent / "results/codenet_confirmatory_v2/gumtree/actions.tsv"
    moves = set()
    with archive.open() as stream:
        for row in stream:
            fields = row.rstrip("\n").split("\t")
            if len(fields) == 7 and fields[-1].isdigit() and int(fields[-1]) > 0:
                moves.add(fields[0])
    probability *= [1.65 if value in moves else 1 for value in meta["sample_id"]]
    rng = np.random.default_rng(SEED)
    selection = rng.choice(len(role), size=SAMPLE_SIZE, replace=False, p=probability / probability.sum())
    selected = {int(position): i for i,position in enumerate(selection)}
    records = []
    offset = 0
    for batch in pq.ParquetFile(DATASET).iter_batches(batch_size=4096,
            columns=["sample_id", "program_before", "program_after", "language_before"]):
        positions = [i for i in range(len(batch)) if offset + i in selected]
        if positions:
            for pos, row in zip(positions, batch.take(positions).to_pylist()):
                records.append((selected[offset + pos], row))
        offset += len(batch)
    private = HERE / "annotation" / "private"
    private.mkdir(parents=True, exist_ok=True)
    with (private / "blinded_cases.jsonl").open("w") as stream:
        for number, row in sorted(records):
            packet = {"case_id": f"N{number+1:03d}", "language": row["language_before"],
                      "before": row["program_before"], "after": row["program_after"]}
            stream.write(json.dumps(packet, ensure_ascii=False) + "\n")
    key = [{"case_id": f"N{i+1:03d}", "row": int(pos), "source_pair": meta["sample_id"][pos],
            "language": meta["language_before"][pos], "transition": meta["label_value"][pos],
            "edit_cost": int(edit[pos, 3]), "structural_proxy": int(structural_proxy[pos]),
            "multiline_proxy": bool(multiline[pos]), "selection_role": (*RELATIONAL, "none")[categories[pos]],
            "gumtree_move_cue": meta["sample_id"][pos] in moves} for i,pos in enumerate(selection)]
    write_table(private / "selection_key.csv", key)
    atomic_json(OUT / "annotation_sample_receipt.json", {"rows": len(key), "seed": SEED,
                "languages": dict(Counter(x["language"] for x in key)), "cohort_sha256": file_digest(DATASET),
                "packet_sha256": file_digest(private / "blinded_cases.jsonl"), "human_annotation_count": 0,
                "selection_scope": "weighted heterogeneous challenge sample; not a prevalence estimate",
                "selection_covariates": ["language", "verdict transition", "token edit cost", "first positive role",
                                         "raw AST edit magnitude proxy", "operation mix", "multi-line change",
                                         "Java GumTree move cue"]})
    write_table(HERE / "annotation" / "review_template.csv",
                [{"case_id": x["case_id"], "feature": "", "event_present": "", "old_span": "",
                  "new_span": "", "state": "", "rationale": ""} for x in key])


def controlled_challenge():
    out = []
    for case, old, new, target, expected in PROBES:
        before, after = ("def f(x, y, a):\n" + "\n".join(f"    {line}" for line in block.splitlines()) + "\n"
                         for block in (old, new))
        result = extract(before, after, "python", include_events=True)
        found = result["available"] and bool(result["relational"][RELATIONAL.index(target)])
        out.append({"case": case, "tested_feature": target, "expected": expected, "observed": found,
                    "agreement": expected == found, "before": before, "after": after,
                    "spans": result.get("events", [])})
    atomic_json(OUT / "annotation_challenge.json", {"cases": out,
                "agreement": sum(x["agreement"] for x in out), "total": len(out),
                "scope": "Detector presence for one prespecified feature per fixture; no complete independent event inventory."})


if __name__ == "__main__":
    controlled_challenge()
    natural_sample()
