"""Verify independently reconstructable quantities and write the completion audit."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import subprocess

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import f1_score

from deltacode.pbs import ROOT, read_plan, receipt_valid
from deltacode.quixbugs import write_csv

ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results"


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def check():
    subprocess.run(["sha256sum", "-c", "artifacts/quixbugs_protocol.sha256"], cwd=ROOT, check=True)
    source = pq.read_table(RESULTS / "codenet_pilot/samples.parquet").to_pylist()
    indexed = {row["sample_id"]: row for row in source}
    raw = rows(RESULTS / "quixbugs/scores.csv")
    metrics = rows(RESULTS / "quixbugs/metrics.csv")
    queries = defaultdict(list)
    for row in raw:
        queries[row["query"], row["method"]].append(row)
    per_method = defaultdict(list)
    for (query, method), candidates in queries.items():
        scores = [float(row["similarity"]) for row in candidates]
        relevant, = [float(row["similarity"]) for row in candidates if row["relevant"] == "True"]
        low = 1 + sum(value > relevant for value in scores)
        high = sum(value >= relevant for value in scores)
        per_method[query.split("/")[-1], method].append(np.mean([1 / i for i in range(low, high + 1)]))
    for row in metrics:
        assert np.isclose(float(row["mrr"]), np.mean(per_method[row["direction"], row["method"]]))
    predictions = defaultdict(list)
    for row in rows(RESULTS / "codenet_pilot/predictions.csv"):
        assert indexed[row["sample_id"]]["label_value"] == row["label"]
        predictions[row["seed"], row["method"]].append(row)
    for row in rows(RESULTS / "codenet_pilot/metrics.csv"):
        subset = predictions[row["seed"], row["method"]]
        assert int(row["test"]) == len(subset)
        assert np.isclose(float(row["macro_f1"]),
                          f1_score([p["label"] for p in subset], [p["prediction"] for p in subset], average="macro"))
        test_ids = {p["sample_id"] for p in subset}
        keys = ("source_hash_before", "source_hash_after", "normalized_hash_before", "normalized_hash_after")
        before = {sample[key] for sample in source if sample["sample_id"] not in test_ids for key in keys}
        after = {sample[key] for sample in source if sample["sample_id"] in test_ids for key in keys}
        assert not before & after
    known = {"SUBMITTING", "RUNNING", "FAILED", "BLOCKED", "PLANNED", "COMPLETED", "NOT_APPLICABLE", "INVALIDATED"}
    scheduler = json.loads((ARTIFACTS / "dispatch/jobs.json").read_text())
    for key, value in scheduler.items():
        assert value["status"] in known
        if value["status"] == "COMPLETED":
            stage = json.loads((ARTIFACTS / "dispatch" / f"{key}.json").read_text())
            assert receipt_valid(stage), stage["name"]
    assert (ROOT / "paper/main.pdf").read_bytes().startswith(b"%PDF")
    return scheduler


def write_report(scheduler):
    matrix = [
        ("Local preregistration", "COMPLETED", "H1–H8 and grouped primary contrasts recorded"),
        ("Structured literature", "PLANNED", "Targeted survey and novelty matrix; full reproducibility review pending"),
        ("Environment and GPU validation", "COMPLETED", "Two A100s and downstream CPU validation on OpenPBS"),
        ("Four-language extractor checks", "COMPLETED", "Controlled parser, direction and collision tests"),
        ("Full extractor validation", "PLANNED", "Independent annotations and broader fixture coverage"),
        ("QuixBugs full aligned retrieval", "COMPLETED", "Forty paired tasks, full index and paired task bootstrap"),
        ("ManySStuBs4J fragment coverage", "COMPLETED", "Official sstubs release; low coverage under fixed Java envelope"),
        ("TSSB-3M cleaned statement profile", "COMPLETED", "Stratified sample of 5000 released snippets; weak-label descriptives"),
        ("Analytical observability examples", "COMPLETED", "Operand-order collision in four front ends"),
        ("CodeNet explicit five-seed pilot", "COMPLETED", "2547 pairs; exact and normalized split endpoint checks"),
        ("CodeBERT frozen 256/512 pilot", "COMPLETED", "Pinned checkpoint; four reductions; common group splits"),
        ("Specialized reproduction", "PLANNED", "Verified sources; released code and baseline execution pending"),
        ("Human extractor annotations", "BLOCKED", "200 cases prepared; independent review unavailable in this run"),
        ("External benchmark execution beyond QuixBugs", "PLANNED", "Benchmark-specific toolchains and oracle coverage pending"),
        ("Patch correctness and repair-tool holdout", "PLANNED", "Label adjudication and cross-source deduplication pending"),
        ("LODO and independent external generalization", "PLANNED", "Compatible nonoverlapping labelled corpora pending"),
        ("Fixed-compute scaling and serving throughput", "PLANNED", "Matched warm latency and storage are covered separately"),
        ("Preregistered Holm-adjusted inference", "PLANNED", "Several primary endpoints still lack eligible reference evidence"),
        ("IEEE-style evidence draft", "COMPLETED", "Compiled and linked to generated tables"),
        ("Journal manuscript and full supplement", "PLANNED", "Full campaign results pending"),
    ]
    revised = RESULTS / "codenet_confirmatory_v2"
    v2_plan = read_plan(ROOT / "configs/experiments/confirmatory_v2.json")
    completed = sum(scheduler.get(stage["id"], {}).get("status") == "COMPLETED"
                    for stage in v2_plan.values())
    matrix.append(("CodeNet v2 downstream campaign", "COMPLETED" if completed == len(v2_plan) else "RUNNING",
                   f"{completed}/{len(v2_plan)} verified stages including four encoders, controls and calibration"))
    if (revised / "leakage_validation.json").is_file() and (revised / "evaluation.json").is_file():
        matrix.append(("Regrouped CodeNet v2 five-seed evaluation", "COMPLETED",
                       "153388 pairs with 98 verified residual clone links reconciled"))
    for name, path, note in (
        ("Executable bounded-domain behavior", RESULTS / "behavioral_probe/executable_evaluation.json",
         "Four runtimes cross-checked 289 inputs for each side of 14 authored edits"),
        ("H4 full cohort family contrast", revised / "family_ablation/evaluation.json",
         "Five splits with validation-selected single-family comparison and paired group bootstrap"),
        ("Exact linear-logit SHAP", revised / "linear_attribution/evaluation.json",
         "Five frozen models reproduced; held-out attribution additivity checked"),
        ("Equal-dimensionality comparisons", revised / "equal_dimension/evaluation.json",
         "Ten methods and five splits with 45-dimensional training-only projections"),
        ("Synthetic annotation oracle", RESULTS / "annotation_audit/synthetic_oracle.json",
         "Known-answer structural and literal edit renderings with direction reversal"),
        ("SWE-bench project holdout", RESULTS / "swe_lomo_recovery/project_holdout.json",
         "Project-disjoint and exact-endpoint-group-disjoint recorded-outcome evaluation"),
        ("H5 raw-node transfer comparison", revised / "transfer/evaluation.json",
         "Five frozen splits with problem-disjoint and unseen-language targets"),
        ("CodeNet temporal sensitivity", revised / "temporal/evaluation.json",
         "Three UTC cutoffs with historically new groups in the frozen cohort"),
        ("H7 paired warm efficiency", revised / "efficiency/evaluation.json",
         "Matched static and frozen encoder timings and float32 storage"),
        ("QuixBugs Python upstream tests", RESULTS / "quixbugs_execution/evaluation-python.json",
         "Task-level pass, fail, timeout, and runner statuses"),
        ("QuixBugs Java upstream tests", RESULTS / "quixbugs_execution/evaluation-java.json",
         "Task-level pass, fail, timeout, and runner statuses"),
    ):
        if path.is_file():
            status = "COMPLETED"
        else:
            status = "PLANNED"
        matrix.append((name, status, note))
    annotation = RESULTS / "annotation_audit/local_evaluation.json"
    if annotation.is_file():
        outcome = json.loads(annotation.read_text())["overall"]
        matrix.append(("Offline LLM annotation audit", "COMPLETED",
                       f"{outcome['scored_cases']}/{outcome['cases']} scorable cases, "
                       f"{outcome['model_abstentions']} abstentions, "
                       f"disagreement count {outcome['model_disagreements']}"))
    encoder_lease = v2_plan["codenet-v2-remaining-encoders"]
    if scheduler.get(encoder_lease["id"], {}).get("status") == "COMPLETED":
        matrix.append(("Single-GPU worker recovery", "COMPLETED",
                       "The initial device assignment failure was superseded by the verified UniXcoder and CodeT5 lease"))
    confirmed = RESULTS / "codenet_confirmatory"
    apr = RESULTS / "apr_confirmatory/evaluation.json"
    if apr.exists():
        matrix.append(("Generated-only APR reconstruction and grouped fit", "COMPLETED",
                       "542 unique candidates; source and label are confounded"))
    if (confirmed / "cohort.json").is_file():
        matrix.append(("CodeNet frozen full cohort", "COMPLETED",
                       "153388 eligible pairs across 2010 connected groups"))
    if (confirmed / "evaluation.json").is_file():
        duplicate_summary = confirmed / "duplicate_audit/summary.json"
        if duplicate_summary.exists():
            observed = json.loads(duplicate_summary.read_text())["crossgroup_pairs"]
            status = "INVALIDATED" if observed else "COMPLETED"
            note = f"Five split results; residual screen flagged {observed} crossgroup candidate pairs"
        else:
            status, note = "RUNNING", "Five-seed fit finished; independent residual duplicate screen pending"
        matrix.append(("CodeNet five-seed confirmatory evaluation", status, note))
    if (RESULTS / "defects4j_static/summary.json").exists():
        matrix.append(("Defects4J developer source profile", "COMPLETED",
                       "815 full-source pairs including 119 multifile patches"))
    if (RESULTS / "behavioral_probe/summary.json").exists():
        matrix.append(("Bounded-domain behavioral probe", "COMPLETED",
                       "Four language renderings of 14 independently specified arithmetic cases"))
    if any((RESULTS / name / "evaluation.json").is_file() for name in ("swe_lomo", "swe_lomo_recovery")):
        matrix.append(("SWE-bench three-family generator and task holdouts", "COMPLETED",
                       "Published test-resolution labels and task-disjoint checks"))
    ablations = RESULTS / "codenet_pilot/exploratory_ablations.json"
    matrix.append(("CodeNet pilot ablations and LOLO-B",
                   "COMPLETED" if ablations.exists() else "RUNNING",
                   "Engineering results only"))
    write_csv(ARTIFACTS / "completion_matrix.csv", [
        dict(experiment=name, status=status, evidence=evidence) for name, status, evidence in matrix
    ])
    (ARTIFACTS / "FINAL_EXPERIMENT_AUDIT.md").write_text(
        "# DeltaCode experiment audit\n\n"
        "**Campaign status is incomplete.**\n\n"
        "The audit checked the retrieval protocol digest, reconstructed the retrieval MRR and "
        "pilot macro-F1 from stored example predictions, verified cross-side endpoint disjointness "
        "on each CodeNet split, validated all completed scheduler artifact receipts, and checked "
        "the compiled draft PDF signature.\n\n"
        + "\n".join(f"- **{status}** — {name}. {evidence}." for name, status, evidence in matrix)
        + "\n\nSee the limitation report and current status manifest for the "
          "experimental prerequisites that remain unresolved.\n"
    )
    (ARTIFACTS / "RESEARCH_COMPLETION_REPORT.md").write_text(
        "# DeltaCode research completion report\n\n"
        "This release contains a four-language static extractor, a 45-coordinate training-only "
        "selection procedure, QuixBugs retrieval and upstream test outcomes, controlled "
        "counterexamples, the regrouped CodeNet cohort, and a verified OpenPBS GPU-to-CPU workflow.\n\n"
        "The local representation gains about 0.106 pooled MRR over edited-token cosine on the "
        "fixed QuixBugs index. The control wins for Python queries. The grouped bootstrap "
        "interval is conditional on the fixed candidate index. In controlled examples, "
        "operand reversal under subtraction produces the same static representation as "
        "parenthesization in Python, Java, C, and C++.\n\n"
        "The CodeNet v2 results include full-cohort direction and family contrasts, transfer checks, "
        "four frozen encoders, and matched warm latency and storage measurements. The mean "
        "signed-minus-absolute contrast is negative. CodeNet v1 is withheld after the residual "
        "clone screen. The offline annotation audit yielded zero scorable natural edits.\n\n"
        "Independent human reference judgments, broader independently witnessed behavior, "
        "external generalization, specialized baselines, and the preregistered inference family "
        "remain open. See the [experiment audit](FINAL_EXPERIMENT_AUDIT.md) and "
        "[study handoff](FULL_STUDY_HANDOFF.md).\n"
    )


if __name__ == "__main__":
    write_report(check())
