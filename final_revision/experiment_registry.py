"""Reconcile PBS and verified scientific outputs without treating scheduling as completion."""

import csv
import json
from pathlib import Path
import re
import subprocess

from common import HERE, OUT, PLAN, write_table


def count(root, pattern):
    return sum(path.is_file() for path in root.glob(pattern))


def has(name):
    return (OUT/name).is_file()


def main():
    pbs=(HERE/"manifests/pbs_jobs.txt").read_text().splitlines()
    jobs=sorted(set(pbs),key=lambda item:int(item.split(".")[0]))
    proc=subprocess.run(["qstat","-xf",*jobs],text=True,capture_output=True,check=False)
    fields={}
    for record in re.split(r"(?=^Job Id: )",proc.stdout,flags=re.M):
        if not record.startswith("Job Id: "): continue
        name=record.splitlines()[0].split()[-1]
        values=dict(re.findall(r"^    ([\w.]+) = ([^\n]+)",record,flags=re.M))
        fields[name]=values
    adjustments=OUT/"next_revision/scheduling_adjustments.json"
    planned_stops={r["job"] for r in json.loads(adjustments.read_text())} if adjustments.exists() else set()
    job_rows=[]
    for job in jobs:
        row=fields.get(job,{})
        number=job.split(".")[0]
        log=next(iter(sorted((HERE/"logs").glob(f"*{number}.hn01.log"))),None)
        stage=row.get("Job_Name","")
        job_rows.append({"job":job,"configuration":stage,
                         "state":row.get("job_state","UNKNOWN"),"exit_status":row.get("Exit_status"),
                         "walltime":row.get("resources_used.walltime"),"cpu_time":row.get("resources_used.cput"),
                         "memory":row.get("resources_used.mem"),"resource_request":row.get("Resource_List.select"),
                         "created":row.get("ctime"),"finished":row.get("obittime"),
                         "log":str(log.relative_to(HERE)) if log else "",
                         "validation":"planned stop after saved stage; verify retained receipts" if job in planned_stops else "check runner receipts independently" if row.get("Exit_status")=="0"
                         else "inspect failure" if row.get("Exit_status") else "pending"})
    write_table(HERE/"reports/pbs_execution_status.csv",job_rows)

    fold_output=OUT/"prediction"
    def fitted(pattern):
        return count(fold_output,pattern)
    def indexed(stage, pattern, planned, detail):
        n=count(OUT/stage,pattern)
        return ("complete" if n==planned else "partial" if n>0 else "pending",f"{n}/{planned} {detail}")
    prior=fitted("*/known-prior_probability.json")
    matched=fitted("*/known-context_l5.json")
    lexical=fitted("*/code-lexical_l5.json")
    sparse=count(OUT/"sparse_sensitivity","*/code-lexical_l5.json")
    graph=fitted("*/code-encoder_l5.json")
    mlp=count(OUT/"learner_sensitivity/mlp","*/*/code-*.json")
    retrieval_bins=0
    if has("retrieval_summary.csv"):
        with (OUT/"retrieval_summary.csv").open() as stream:
            retrieval_bins=len({(r["source"],r["target"]) for r in csv.DictReader(stream)})
    notes=[
        (1,"Artifact and numerical audit","partial" if (HERE/"manifests/integrity.json").is_file() else "pending","manifests/integrity.json",
         "Archive digest, frozen source, split membership, authored artifacts and historical fusion receipts checked. Historical numerical references reused from their recorded independent reconstruction."),
        (2,"Prior-verdict prediction","complete" if min(prior,matched,lexical,graph)==5 else "partial","results/prediction",
         f"{prior}/5 context-prior fits, {matched}/5 joint-context L5 fits, {lexical}/5 selected lexical hybrids, {graph}/5 primary GraphCodeBERT L5 fits."),
        (3,"Conditional information and collisions","complete" if has("information_complete.json") else "pending","results/conditional_information.csv",
         "Finite-cohort conditional entropy, ceilings, pair counts, mixed groups, uniqueness and collision quantiles. Includes signed recoding and nuisance diagnostics."),
        (4,"Learner-matched lexical and fusion controls","partial" if lexical or sparse else "running","results/prediction; results/sparse_sensitivity",
         f"{lexical}/5 validation-selected lexical L5 logistic fits and {sparse}/5 fixed-budget class-weighted lexical L5 fits. The matched unweighted edited-token TF--IDF contrasts have 10,000 paired group resamples per split. SVM/projection sensitivity is limited; AST paths and GumTree action TF--IDF are not included."),
        (5,"Optimization convergence and MLP stabilization","partial","results/prediction; results/learner_sensitivity",
         f"{mlp}/45 primary validation-stabilized MLP receipts; extended 10,000-iteration refits converge on all 20 selected signed/L5 fits across four frozen encoders. Sparse LinearSVC has 5/6 seed-42 arms saved; the sixth lexical-relational fit exceeded its six-hour walltime (PBS exit -29); warnings on lexical arms remain tracked in PBS. The full historical factorial is not wholly refit to convergence."),
        (6,"Independent confirmatory evaluation","partial" if has("confirmatory_inventory.json") else "pending","results/confirmatory_inventory.json; results/confirmation_gate.json",
         ("4,487 unused-problem pairs; all nine classes meet support 20. Historical model predictions were frozen before test-label access. Author overlap and capped clone-screen qualifiers apply. Strict unseen-author screen retained 1,029 and failed the 2,000-row gate. This is a source-screened follow-up, not external replication." if has("confirmation_gate.json") else
          "Strict author-disjoint source-only inventory retained 1,029 pairs. Broadened unused-problem source screen is pending.")),
        (7,"Author and clone leakage controls","partial" if has("leakage_designs.json") else "pending","results/leakage_designs.json; results/leakage_support.csv",
         "Strict joint graph exceeds 99.98% in one component. Purged sensitivity and author labels separately. Raw/normalized endpoint overlaps and documented clone links audited."),
        (8,"Full-eligible leave-one-language-out","partial","results/transfer",f"{count(OUT/'transfer','*[a-z]-42/support.json')}/4 full-eligible target languages at seed 42; five-split archived raw counts kept as a separate comparison."),
        (9,"Language normalization","partial","results/transfer; ../results/codenet_confirmatory_v2/transfer",
         "Namespaced and shared raw counts, normalized static families, and explicit language ID. Full width-matched residual re-evaluation remains outstanding."),
        (10,"Natural extraction validation","requires_independent_humans" if has("annotation_sample_receipt.json") else "pending",
         "annotation/GUIDE.md; annotation/private/blinded_cases.jsonl; results/annotation_challenge.json",
         "500 blinded natural cases and 13 mechanically scoped Python probes. No reference annotations, natural-event scores, or agreement estimates."),
        (11,"Expanded behavioral benchmark","partial" if has("behavior_metrics.csv") else "pending","results/behavior_fixtures.json; results/behavior_auc_intervals.csv",
         "312 authored contextualized templates in 26 transformation families, four languages, finite-domain verified. No neural behavioral baselines or independently witnessed natural benchmark."),
        (12,"Hard-negative cross-language retrieval","partial" if retrieval_bins else "pending","results/retrieval_summary.csv; results/retrieval_group_intervals.csv",
         f"{retrieval_bins}/12 directions, target pools from 24 to 312 and explicit hard-negative policy. No 500-case index or change-model neural baseline."),
        (13,"External repository and generator generalization","partial" if has("swe_metrics.csv") else "running","results/swe_metrics.csv; results/swe_folds.csv",
         "Task- and endpoint-purged within-SWE candidate comparisons. No relabeling of repository test resolution as CodeNet transitions."),
        (14,"Feature-family ablation","partial","results/ablations; results/interactions",
         "17 schema-based families with drop, alone, add-to-original and noise replacements for two learners at seed 42. Five prespecified pairwise feature-family interaction contrasts also ran on seed 42. The full five-split ablation remains outstanding."),
        (15,"Dependency feature validity and coverage","partial","results/dependency_coverage.csv; results/annotation_challenge.json",
         "Coverage reported separately for argument availability, argument-reference deltas and control ancestry. No new general dataflow feature claimed."),
        (16,"Collision stress tests","partial","results/conditional_information.csv; manuscript/figures/ceiling_and_accuracy.pdf",
         "Identifiers and hashes diagnostic only. Also noise, coarse quantization, random projection, length and invertible recoding. No separate lexical fingerprint stress arm."),
        (17,"Alignment sensitivity","partial" if has("alignment_challenge.csv") else "pending","results/alignment_challenge.csv",
         "Path, sequence, parent-aware and hybrid evaluated on authored probes. No independently judged natural alignment benchmark or end-to-end replace decision."),
        (18,"Stronger frozen fusion","partial","results/prediction",
         "Extended 4-encoder signed/L5 fits converge in every fold. Cached Qwen 1.5B/7B endpoint combinations and validation calibration cover five historical folds on the 5,000-pair sample. Full-population decoder extraction is not completed."),
        (19,"Temporal robustness","partial","results/transfer",
         "Three historical cutoffs, training-only fits and earlier-group validation. Drift diagnostics not yet complete."),
        (20,"Calibration and selective prediction","partial" if has("calibration/42/metrics.csv") else "running","results/calibration",
         "Seed-42 validation-only calibration curves and selective-risk bins; cached Qwen 1.5B/7B temperature fits on all five sampled folds. Calibration remains conditional on these fitted models and samples."),
        (21,"Statistical reliability","partial","results/conditional_bootstrap.csv; results/behavior_auc_intervals.csv",
         "10,000 group bootstrap draws per new primary historical contrast and three MLP initializations. No independent five-split population test."),
        (22,"Efficiency and compactness","partial" if has("efficiency_cpu_summary.csv") else "running","results/efficiency_cpu_summary.csv",
         "Matched CPU source-pair timings with size strata and historical GPU records. No new matched accelerator profiling or serving claims."),
        (23,"Qualitative evidence","partial" if has("qualitative_casebook.json") else "pending","results/qualitative_casebook.json",
         "Resolved and unresolved collisions, harms, disagreements and controlled witnesses. Natural edits retain verdict labels only."),
    ]
    nextroot=OUT/"next_revision"
    token_done=count(nextroot,"*/known-tokens_original_roles.json")
    code_done=count(nextroot,"*/code-tokens_original_roles.json")
    encoder_done=count(nextroot,"42/code-encoder_tokens*.json")
    notes.extend([
        (24,"Direct role attribution above context","complete" if (nextroot/"paired_contrasts.csv").is_file() else "pending","results/next_revision/paired_contrasts.csv; results/next_revision/class_metrics.csv",
         "Both entire-vector and incremental-role contrasts recomputed from saved predictions with 10000 paired group resamples per historical split; class precision, recall and confusion counts included."),
        (25,"Direct role increment above fixed edited tokens","complete" if token_done==5 and code_done==5 else "partial","results/next_revision",
         f"{token_done}/5 known-prior joint-language-context enriched fits; {code_done}/5 code-only enriched fits. Common train-only TFIDF, scaling, validation selection and convergence schedule; predictions retained."),
        (26,"Representative encoder with edited tokens","complete" if encoder_done==4 else "partial","results/next_revision/42",
         "Prespecified GraphCodeBERT signed endpoint: existing encoder and encoder+L5 reused; encoder+tokens and encoder+tokens+L5 fitted on seed42 with fixed vocabulary and common validation selection."),
        (27,"Independent natural-edit annotation preparation","requires_independent_humans","annotation/REVIEW_WORKFLOW.md; results/next_revision/annotation_export.json",
         "Two blinded blank reviewer packets, provenance forms, pilot fixtures, adjudication form, exhaustive reference procedure, one-to-one event scorer and fixture checks. Private event counts match vector coordinates; no human labels or agreement fabricated.")])
    natural=OUT/"next_revision/external_changeguard"
    wide=OUT/"next_revision/external_changeguard_expanded"
    notes.extend([
        (28,"Natural-change annotation repository transfer","complete" if (natural/"verification.json").exists() and (wide/"verification.json").exists() else "partial",
         "results/next_revision/external_changeguard; results/next_revision/external_changeguard_expanded",
         "224 released author-labeled Python function pairs,10 repository holdouts,70 selected fits per grid; two-point locked protocol and explicit exploratory seven-point sensitivity. All predictions and label joins reverified. This is distinct from feature-event annotation and CodeNet zero-shot transfer."),
        (29,"Unchanged-callee behavioral collision diagnostic","complete" if (nextroot/"unchanged_context_diagnostic.json").exists() else "pending",
         "results/next_revision/unchanged_context_diagnostic.json",
         "Two authored call-permutation contexts in four languages,367 inputs per endpoint; original, original+roles and L0--L5 collide despite different bounded outcomes. Separate from312-template performance benchmark. JDK8 compile failure retained; corrected JDK11 run verified.")])
    write_table(HERE/"reports/experiment_status.csv",[
        {"section":i,"experiment":name,"status":status,"artifact":path,"validation_scope":notes,
         "configuration":{28:"next_revision/external_protocol.json; external_expanded_protocol.json",29:"next_revision/context_diagnostic_protocol.json"}.get(i,"next_revision/protocol.json" if i>=24 else "protocol.json or the linked runner"),"job_runtime_source":"reports/pbs_execution_status.csv"}
        for i,name,status,path,notes in notes])
    print(f"Recorded {len(jobs)} PBS attempts and {len(notes)} experiment requirements.")


if __name__=="__main__":
    main()
