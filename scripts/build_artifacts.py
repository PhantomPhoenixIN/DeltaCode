"""Regenerate artifact manifest, inventories, tables and measured figures."""
from collections import Counter, defaultdict
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

import pyarrow as pa
import pyarrow.parquet as pq

from dataset_feasibility import collect
from deltacode.pbs import ROOT, atomic_json, file_digest
from deltacode.quixbugs import write_csv
from deltacode.representation import FEATURES, KINDS

RESULTS = ROOT / "results"
ARTIFACTS = ROOT / "artifacts"
MANIFEST = ROOT / "data/manifests"


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def inventory():
    rows = []
    for kind in FEATURES:
        family = ("syntax_structure" if kind in KINDS else "contextual_operator"
                  if kind.endswith("_operator") else "operator_spelling")
        for form in ("signed", "relative", "local_old", "local_new"):
            definitions = {"signed": "n_after - n_before", "relative": "(n_after - n_before)/max(n_after,n_before,1)",
                           "local_old": "unmatched observations in older version",
                           "local_new": "unmatched observations in newer version"}
            rows.append(dict(feature_id=f"{form}.{kind}", feature_name=f"{form} {kind}", feature_family=family,
                             computational_question=f"How does observable {kind} evidence differ?",
                             mathematical_definition=definitions[form],
                             extraction_algorithm="Tree-sitter and canonical observation sequence",
                             supported_languages="python|java|c|cpp", required_context="parseable file pair",
                             value_range="[-1,1]" if form == "relative" else "integer counts or differences",
                             missing_value_policy="whole pair unavailable on parse failure",
                             direction_reversal_behavior=("negates" if form in ("signed", "relative")
                                                          else "exchanges old and new"),
                             known_limitations="syntax proxy; mapping completeness and runtime meaning vary by language"))
    write_csv(ARTIFACTS / "representation_inventory.csv", rows)


def provenance():
    release_identifiers = {
        "sstubs": {"dataset_id": "ManySStuBs4J", "version": "zenodo:3653444",
                   "source_url": "https://zenodo.org/records/3653444"},
        "ctssb_data_1M.zip": {"dataset_id": "TSSB-3M cleaned subset", "version": "zenodo:10217373",
                              "source_url": "https://zenodo.org/records/10217373"},
    }
    source = ROOT / "content/datasets"
    repositories = []
    for repo in sorted(source.iterdir()):
        if repo.name.startswith(".") or not (repo / ".git").is_dir():
            continue
        revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        url = subprocess.check_output(["git", "-C", str(repo), "remote", "get-url", "origin"], text=True).strip()
        licenses = [p for p in repo.glob("LICENSE*") if p.is_file()]
        repositories.append(dict(dataset_id=repo.name, version=revision, source_url=url,
                                 license_files=[p.name for p in licenses],
                                 license_hashes={p.name: file_digest(p) for p in licenses},
                                 acquisition="git shallow clone, LFS filters disabled"))
    archives = []
    for name, provenance in release_identifiers.items():
        item = source / "releases" / name
        if item.is_file():
            archives.append({**provenance, "release_file": name, "sha256": file_digest(item),
                             "license": "CC-BY-4.0", "acquisition": "verified Zenodo archive"})
    atomic_json(MANIFEST / "downloads.json", repositories + archives)
    datasets = repositories + [
        {"dataset_id": "CodeNet", "version": None, "source_url": "https://github.com/IBM/Project_CodeNet",
         "acquisition": "existing local extracted metadata and source, archive revision unverified"},
        {"dataset_id": "LLMBugFix", "acquisition": "local header inspection only"},
        {"dataset_id": "refactoring_oracles", "source_url": "https://github.com/tsantalis/RefactoringMiner",
         "acquisition": "artifact indexed"},
    ]
    datasets.extend(archives)
    atomic_json(MANIFEST / "datasets.json", datasets)
    atomic_json(MANIFEST / "checksums.json", {
        str(p.relative_to(ROOT)): file_digest(p) for p in (
            RESULTS / "quixbugs/samples.parquet", RESULTS / "codenet_pilot/samples.parquet",
            ROOT / "configs/experiments/preregistration.md")
    })
    write_csv(MANIFEST / "licenses.csv", [
        {"dataset_id": dataset["dataset_id"], "license": "MIT" if dataset["dataset_id"] == "QuixBugs" else dataset.get("license", ""),
         "license_file": "|".join(dataset.get("license_files", [])),
         "status": "verified release attribution" if dataset["dataset_id"] == "QuixBugs" or dataset.get("license") else "review pending"}
        for dataset in datasets
    ])
    write_csv(MANIFEST / "label_provenance.csv", [
        {"dataset_id": "QuixBugs", "label_type": "aligned_algorithm", "source": "paired benchmark filenames"},
        {"dataset_id": "CodeNet", "label_type": "judge_transition", "source": "released metadata statuses"},
    ])
    write_csv(MANIFEST / "exclusions.csv", [dict(dataset_id="QuixBugs", **row)
                                         for row in read_csv(RESULTS / "quixbugs/exclusions.csv")])
    quix = json.loads((RESULTS / "quixbugs/statistics.json").read_text())
    code = json.loads((RESULTS / "codenet_pilot/summary.json").read_text())
    records = [
        {"dataset": "QuixBugs retrieval", "eligible": quix["eligible"], "parseable_candidates": quix["parsed_pairs"],
         "candidate_pairs": quix["paired_files"], "groups": quix["tasks"], "languages": "Java=40;Python=40"},
        {"dataset": "CodeNet engineering pilot", "eligible": code["rows"], "parseable_candidates": code["rows"],
         "candidate_pairs": "", "groups": code["groups"], "languages": json.dumps(code["languages"])},
    ]
    sstubs_path = RESULTS / "sstubs/summary.json"
    if sstubs_path.exists():
        sstubs = json.loads(sstubs_path.read_text())
        records.append({"dataset": "ManySStuBs4J fragment profile",
                        "eligible": sstubs["parsed_fragments"],
                        "parseable_candidates": sstubs["parsed_fragments"],
                        "candidate_pairs": sstubs["release_records"],
                        "groups": sstubs["projects_among_parsed"], "languages": "Java"})
    tssb_path = RESULTS / "tssb/summary.json"
    if tssb_path.exists():
        tssb = json.loads(tssb_path.read_text())
        records.append({"dataset": "TSSB-3M cleaned fragment profile", "eligible": tssb["parsed"],
                        "parseable_candidates": tssb["parsed"], "candidate_pairs": tssb["selected"],
                        "groups": tssb["selected_projects"], "languages": "Python"})
    write_csv(MANIFEST / "dataset_statistics.csv", records)
    collect()


def annotation_sample():
    table = pq.read_table(RESULTS / "codenet_pilot/samples.parquet",
                          columns=["sample_id", "language_before", "program_before", "program_after",
                                   "split_group_id"]).to_pylist()
    buckets = defaultdict(list)
    for row in sorted(table, key=lambda r: hashlib.sha256(r["sample_id"].encode()).hexdigest()):
        buckets[row["language_before"]].append(row)
    samples = []
    for language, rows in sorted(buckets.items()):
        per_group = defaultdict(list)
        for row in rows:
            per_group[row["split_group_id"]].append(row)
        prioritized = (items[depth] for depth in range(max(map(len, per_group.values())))
                       for items in per_group.values() if len(items) > depth)
        for row in list(prioritized)[:50]:
            samples.append({"review_id": f"{language}-{len(samples)+1:03d}",
                            "language": language, "before": row["program_before"],
                            "after": row["program_after"], "changed_properties": "", "spans": "",
                            "uncertainty": "", "reviewer_id": ""})
    output = ROOT / "data/processed"
    output.mkdir(exist_ok=True)
    write_csv(output / "annotation_sample.csv", samples)
    return len(samples)


def result_tables():
    tables = ROOT / "tables"
    tables.mkdir(exist_ok=True)
    retrieval = read_csv(RESULTS / "quixbugs/metrics.csv")
    contrast = read_csv(RESULTS / "quixbugs/paired_bootstrap.csv")[0]
    output = []
    for row in retrieval:
        output.append(" & ".join([row["direction"].title(), row["method"].replace("_", " "),
                                  *[f'{float(row[k]):.3f}' for k in ("mrr", "r1", "r5", "r10")]]) + r" \\")
    (tables / "quixbugs.tex").write_text("\n".join(output) + "\n")
    (tables / "retrieval_contrast.tex").write_text(
        "{:.3f} (95\\% grouped bootstrap interval [{:.3f}, {:.3f}])".format(
            *[float(contrast[field]) for field in ("delta_mrr", "lower_95", "upper_95")])
    )
    pilot = defaultdict(list)
    for row in read_csv(RESULTS / "codenet_pilot/metrics.csv"):
        pilot[row["method"]].append(float(row["macro_f1"]))
    codebert = RESULTS / "codebert_pilot_metrics.csv"
    if codebert.is_file():
        for row in read_csv(codebert):
            pilot[f"CodeBERT {row['length']} {row['method']}"].append(float(row["macro_f1"]))
    (tables / "codenet_pilot.tex").write_text("\n".join(
        f"{method} & {statistics.mean(values):.3f} & {statistics.stdev(values):.3f} " + r"\\"
        for method, values in pilot.items()) + "\n")
    return retrieval


def figure(retrieval):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure_dir = ROOT / "figures"
    figure_dir.mkdir(exist_ok=True)
    methods = ["local", "signed", "absolute", "edited_tokens", "random"]
    descriptions = ["Local counts", "Signed counts", "Absolute counts", "Edited tokens", "Random"]
    fig, axis = plt.subplots(figsize=(6.7, 3.3), layout="constrained")
    for direction, shift, color in (("python", -.18, "#0072B2"), ("java", .18, "#D55E00")):
        metrics = {row["method"]: float(row["mrr"]) for row in retrieval if row["direction"] == direction}
        axis.barh([i+shift for i in range(len(methods))], [metrics[m] for m in methods],
                  height=.32, color=color, label=f"{direction.title()} queries")
    axis.set_yticks(range(len(methods)), descriptions)
    axis.invert_yaxis()
    axis.set(xlabel="Mean reciprocal rank", xlim=(0, .65))
    axis.legend(frameon=False)
    fig.savefig(figure_dir / "quixbugs_retrieval.pdf")
    fig.savefig(figure_dir / "quixbugs_retrieval.svg")
    plt.close(fig)


def progress(samples):
    dispatch = json.loads((ARTIFACTS / "dispatch/jobs.json").read_text())
    sources = []
    for key, value in dispatch.items():
        definition = ARTIFACTS / "dispatch" / f"{key}.json"
        sources.append({"experiment_id": key, "name": json.loads(definition.read_text())["name"]
                        if definition.exists() else None,
                        "job": value.get("job"), "status": value["status"], "attempt": value["attempt"]})
    temporary = ARTIFACTS / "experiment_registry.partial"
    pq.write_table(pa.Table.from_pylist(sources), temporary)
    temporary.replace(ARTIFACTS / "experiment_registry.parquet")
    atomic_json(ARTIFACTS / "progress.json", {
        "registration": "local preregistration and closed-index protocol recorded",
        "four_language_smoke_validation": "COMPLETED",
        "quixbugs_closed_index_retrieval": "COMPLETED",
        "codenet_engineering_pilot": "COMPLETED",
        "controlled_observability": "COMPLETED",
        "annotation_sample_rows": samples,
        "independent_annotation": "PENDING",
        "full_campaign": "INCOMPLETE",
        "scheduler": sources,
    })


if __name__ == "__main__":
    cache = ROOT / "cache"
    cache.mkdir(exist_ok=True)
    with (cache / "build_artifacts.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        inventory()
        provenance()
        retrieval = result_tables()
        figure(retrieval)
        progress(annotation_sample())
        subprocess.run([".venv/bin/python", "scripts/qualitative_cases.py"], cwd=ROOT, check=True)
