"""Rebuild manuscript tables from completed confirmatory artifacts."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics
import subprocess

from deltacode.codenet import SEEDS
from deltacode.pbs import ROOT, atomic_json
from deltacode.quixbugs import write_csv

RESULT = ROOT / "results"
CODE = RESULT / "codenet_confirmatory"
TABLES = ROOT / "tables"


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def stage_artifacts(base, filenames):
    return all((base / name).is_file() for name in filenames)


def table(name, rows):
    (TABLES / (name + ".tex")).write_text("\n".join(
        " & ".join(str(cell).replace("_", r"\_") for cell in row) + r" \\" for row in rows
    ) + "\n")


def codenet():
    screen = CODE / "duplicate_audit/summary.json"
    if not screen.exists():
        return None
    pending = json.loads(screen.read_text())["crossgroup_pairs"]
    approved = CODE.with_name("codenet_confirmatory_v2") if pending else CODE
    if pending and not (approved / "leakage_validation.json").is_file():
        return None
    if not stage_artifacts(approved, ["cohort.json", "evaluation.json"]):
        return None
    rows, directions = [], []
    for seed in SEEDS:
        item = approved / str(seed)
        rows.extend(csv_rows(item / "metrics.csv"))
        directions.extend(csv_rows(item / "directional_bootstrap.csv"))
    write_csv(approved / "all_metrics.csv", rows)
    write_csv(approved / "directional_bootstrap.csv", directions)
    methods = defaultdict(list)
    for row in rows:
        if row["protocol"] == "problem_disjoint":
            methods[row["method"]].append(float(row["macro_f1"]))
    table("codenet_confirmatory", [(method, f"{statistics.mean(vals):.3f}", f"{statistics.stdev(vals):.3f}")
                                    for method, vals in methods.items()])
    summary = json.loads((approved / "cohort.json").read_text())
    (TABLES / "codenet_confirmatory_rows.tex").write_text(f"{summary['eligible']:,}")
    summary["macro_f1"] = {method: statistics.mean(vals) for method, vals in methods.items()}
    summary["mean_directional_contrast"] = statistics.mean(float(row["delta_macro_f1"]) for row in directions)
    return summary


def apr():
    base = RESULT / "apr_confirmatory"
    if not stage_artifacts(base, ["coverage.json", "evaluation.json", "metrics.csv", "predictions.csv"]):
        return None
    methods = defaultdict(list)
    for row in csv_rows(base / "metrics.csv"):
        if row["protocol"] == "bug_disjoint" and row["calibration"] == "none":
            methods[row["method"]].append(float(row["average_precision"]))
    table("apr_confirmatory", [(method, f"{statistics.mean(vals):.3f}", f"{statistics.stdev(vals):.3f}")
                                for method, vals in sorted(methods.items()) if len(vals) > 1])
    summary = json.loads((base / "evaluation.json").read_text())
    summary["average_precision"] = {method: statistics.mean(vals) for method, vals in methods.items()}
    return summary


def supplementary_tables():
    revised = CODE.with_name("codenet_confirmatory_v2")
    if (revised / "leakage_validation.json").is_file():
        encoders = []
        for encoder in ("codebert", "graphcodebert", "unixcoder", "codet5"):
            if not (revised / f"{encoder}_evaluation.json").is_file():
                continue
            for limit in (256, 512):
                averages = defaultdict(list)
                for row in csv_rows(revised / f"{encoder}_{limit}/metrics.csv"):
                    averages[row["method"]].append(float(row["macro_f1"]))
                for method, values in averages.items():
                    encoders.append((encoder, limit, method, f"{statistics.mean(values):.3f}"))
        if encoders:
            table("codenet_neural_confirmatory", encoders)
        controls = revised / "controls"
        if (controls / "complete.json").is_file():
            summaries = defaultdict(list)
            for seed in SEEDS:
                for row in csv_rows(controls / f"{seed}.csv"):
                    if row["category"] in {"family_omission", "family_only", "learner"} and row["macro_f1"]:
                        summaries[row["category"], row["condition"]].append(float(row["macro_f1"]))
            table("codenet_control_summary", [(category, name, f"{statistics.mean(values):.3f}")
                                              for (category, name), values in sorted(summaries.items())])
        calibration = revised / "calibration/calibration_results.csv"
        if (revised / "calibration/complete.json").is_file():
            totals = defaultdict(list)
            for row in csv_rows(calibration):
                totals[row["method"]].append([float(row[key]) for key in
                                               ("log_loss", "brier_multiclass", "ece_top_15")])
            table("codenet_calibration", [(name, *[f"{statistics.mean(column):.3f}"
                                                  for column in zip(*values)])
                                          for name, values in totals.items()])
    transfer = revised / "transfer/evaluation.json"
    if transfer.is_file():
        rows = json.loads(transfer.read_text())["runs"]
        methods = ("normalized", "raw", "raw_shared_spelling")
        table("codenet_transfer", [
            (language, *[f"{statistics.mean(row['scores'][method] for row in rows if row['language'] == language):.3f}"
                         for method in methods])
            for language in ("all", "c", "cpp", "java", "python")
        ])
    recovery = RESULT / "swe_lomo_recovery"
    swe = recovery if (recovery / "evaluation.json").is_file() else RESULT / "swe_lomo"
    if (swe / "evaluation.json").is_file():
        aggregate = defaultdict(list)
        for row in csv_rows(swe / "metrics.csv"):
            if row["protocol"] == "unseen_family_and_task":
                aggregate[row["family"],row["method"]].append(float(row["average_precision"]))
        if aggregate:
            table("swe_lomo", [(family, method, len(values), f"{statistics.mean(values):.3f}")
                               for (family,method), values in sorted(aggregate.items())])


def main():
    jobs = {job: state for job, state in json.loads(subprocess.check_output(
        ["qstat", "-x", "-f", "-F", "json"], text=True, timeout=30
    )).get("Jobs", {}).items() if state.get("Job_Owner", "").split("@")[0] == "swaminathanj"}
    identifiers = {
        "92049", "92050", "92051", "92052", "92053", "92055", "92063", "92064",
        "92065", "92066", "92067", "92068", "92069", "92071", "92072", "92074",
        "92075", "92076", "92077", "92080", "92081", "92082", "92183", "92184",
        "92185", "92199", "92200", "92250", "92251",
        *(str(job) for job in range(92215, 92233)),
    }
    stages = [
        {"job": job_id, "name": job["Job_Name"], "state": job["job_state"],
         "exit_status": job.get("Exit_status")}
        for job_id, job in jobs.items() if job_id.split(".")[0] in identifiers
    ]
    supplementary_tables()
    summary = {"codenet": codenet(), "apr": apr(), "jobs": stages,
               "study_status": "INCOMPLETE"}
    for name, path in (("swe_lomo", RESULT / "swe_lomo/evaluation.json"),
                       ("codenet_cohort", CODE / "cohort.json"),
                       ("codenet_controls", CODE / "controls/complete.json")):
        if path.is_file():
            summary[name] = json.loads(path.read_text())
    atomic_json(ROOT / "artifacts/confirmatory_progress.json", summary)


if __name__ == "__main__":
    main()
