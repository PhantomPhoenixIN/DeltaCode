"""Generate manuscript evidence tables and figures from completed artifacts."""
import csv
import json
from pathlib import Path
from statistics import mean
from subprocess import SubprocessError

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from deltacode.pbs import ROOT, atomic_json, command, file_digest, read_plan
from deltacode.extension_v1.cohort import OUT

MANUSCRIPT = ROOT / "manuscript"
REPORTS = ROOT / "reports"
TABLES = MANUSCRIPT / "tables"
FIGURES = MANUSCRIPT / "figures"
LEARNER_LABELS = {"logistic": "Logistic regression", "histogram": "Histogram boosting",
                  "extra_trees": "Extra Trees", "mlp": "MLP"}
CONTRAST_LABELS = {
    ("signed", "absolute"): "Signed minus absolute",
    ("legacy_relational", "legacy_full"): "Relational addition",
    ("legacy_dependency", "legacy_relational"): "Control proxy addition",
}
DECODER_LABELS = {
    "01_qwen_coder_1_5b": "Qwen2.5-Coder 1.5B",
    "02_qwen_coder_7b": "Qwen2.5-Coder 7B",
}
DECODER_PROFILE_JOB = "92314.hn01"


def get(name):
    return json.loads((OUT / name).read_text())


def tabular(name, rows):
    (TABLES / name).write_text("".join(" & ".join(map(str, row)) + r" \\" + "\n" for row in rows))


def create_figures(retrieval):
    languages = ["c", "cpp", "java", "python"]
    methods = ["lexical_counts", "legacy", "relational", "dependency"]
    rows = retrieval["results"]
    lookup = {(row["query_language"], row["target_language"], row["method"]): row["mrr"]
              for row in rows}
    fig, axes = plt.subplots(1, 4, figsize=(8.6, 2.55), layout="constrained")
    image = None
    for ax, method in zip(axes, methods):
        matrix = np.array([[lookup.get((src, dst, method), np.nan) for dst in languages] for src in languages])
        image = ax.imshow(matrix, vmin=0, vmax=1, cmap="cividis")
        for i, j in zip(*np.where(np.isfinite(matrix))):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                    color="white" if matrix[i, j] < .5 else "black", fontsize=7)
        ax.set_title(method.replace("_", " "), fontsize=9)
        ax.set_xticks(range(4), ["C", "C++", "Java", "Py"], fontsize=8)
        ax.set_yticks(range(4), ["C", "C++", "Java", "Py"], fontsize=8)
        ax.set_xlabel("Target")
    axes[0].set_ylabel("Query")
    fig.colorbar(image, ax=axes, shrink=.70, label="MRR")
    for suffix, dpi in (("pdf", None), ("png", 300)):
        fig.savefig(FIGURES / f"authored_retrieval.{suffix}", dpi=dpi)
    plt.close(fig)


def update_experiment_matrix(decoders, profiles):
    config = ROOT / "configs/extension_v1/campaign.json"
    dispatch = json.loads((ROOT / "artifacts/dispatch/jobs.json").read_text())
    rows = []
    for stage in read_plan(config).values():
        state = dispatch.get(stage["id"], {})
        status = state.get("status", "PLANNED")
        if status == "COMPLETED":
            receipt_path = ROOT / "artifacts/dispatch" / (stage["id"] + ".receipt.json")
            receipt = json.loads(receipt_path.read_text()) if receipt_path.is_file() else {}
            expected = receipt.get("outputs", {})
            if set(expected) != set(stage["outputs"]) or any(
                    not (ROOT / file).is_file() or file_digest(ROOT / file) != sha for file, sha in expected.items()):
                status = "FAILED_VALIDATION"
        rows.append((stage["name"], status, state.get("job", ""), ";".join(stage["outputs"]), ""))
    independent = [
        ("authored-behavior", "behavioral.json", "24 templates, finite-domain oracle"),
        ("authored-retrieval", "authored_retrieval.json", "12 ordered directions"),
        ("authored-statistics", "authored_statistics.json", "10,000 paired template draws"),
        ("normalization-pilot", "normalization_pilot.json", "One 5,000-row sample with four held-out languages"),
    ]
    for name, filename, detail in independent:
        path = OUT / filename
        status = "COMPLETED" if path.is_file() else "PLANNED"
        rows.append((name, status, "", str(path.relative_to(ROOT)), detail))
    rows.append(("humaneval-x-acquisition", "COMPLETED" if (REPORTS / "humaneval_x_manifest.json").is_file()
                 else "PLANNED", "", "reports/humaneval_x_manifest.json", "Source and parser eligibility only"))
    try:
        hybrid_job = json.loads(command("qstat", "-xf", "-F", "json", "92276.hn01"))["Jobs"]["92276.hn01"]
        hybrid_state = "FAILED" if hybrid_job.get("job_state") == "F" else "RUNNING"
    except (KeyError, ValueError, OSError, SubprocessError):
        hybrid_state = "UNKNOWN"
    for model in ("graphcodebert", "unixcoder"):
        path = OUT / "hybrid_pilot" / model / "complete.json"
        status = hybrid_state
        if path.is_file():
            result = json.loads(path.read_text())
            status = "COMPLETED" if len(result["results"]) == 5 and all(
                (path.parent / f"{seed}.parquet").is_file()
                and file_digest(path.parent / f"{seed}.parquet") == row["prediction_sha256"]
                for seed, row in result["results"].items()) else "FAILED_VALIDATION"
        rows.append((f"hybrid-pilot-{model}", status, "92276.hn01",
                     str(path.relative_to(ROOT)), "5,000-row frozen endpoint pilot"))
    for model, (path, result, receipt_path, receipt) in decoders.items():
        rows.append((f"decoder-embeddings-{model}", "COMPLETED", receipt["pbs_job"],
                     str(receipt_path.relative_to(ROOT)), "5,000 pairs and 9,627 distinct endpoints"))
        rows.append((f"hybrid-pilot-{model}", "COMPLETED", result["pbs_job"],
                     str(path.relative_to(ROOT)), "5,000-pair pilot on five grouped splits"))
    for model, (path, _) in profiles.items():
        rows.append((f"decoder-profile-{model}", "COMPLETED", DECODER_PROFILE_JOB,
                     str(path.relative_to(ROOT)), "Warm GPU timing on 64 endpoints"))
    gaps = [
        ("human-annotation", "BLOCKED", "Two independent reviewers have not supplied judgments"),
        ("codenet-v1", "INVALIDATED", "Residual clone links cross initial groups"),
        ("behavioral-natural-external", "PLANNED", "Validated datasets and test harnesses pending"),
        ("humaneval-x-and-cross-dataset-retrieval", "PLANNED", "Aligned cohort and overlap gates pending"),
        ("dedicated-change-baselines", "PLANNED", "Compatibility and reproduction pending"),
        ("modern-frozen-neural-and-endpoint-controls", "PARTIAL" if decoders else "PLANNED",
         "Full-cohort decoder evaluation pending"),
        ("hybrid-complementarity-and-peft", "PLANNED", "Full comparisons pending"),
        ("n0-n5-normalization-and-transfer", "PLANNED", "Normalization and matched transfer evaluations pending"),
        ("learning-curves-and-fixed-compute", "PLANNED", "Matched resource analyses pending"),
        ("approximate-collisions-and-selective-prediction", "PLANNED", "Neighborhood and validation thresholds pending"),
        ("independent-confirmation-and-holm", "PLANNED", "Independent partitions and confirmatory tests pending"),
        ("expanded-cost-and-qualitative-diagnostics", "PLANNED", "Matched profiling and prespecified samples pending"),
    ]
    rows.extend((name, status, "", "", detail) for name, status, detail in gaps)
    with (REPORTS / "experiment_matrix.csv").open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(("experiment", "status", "pbs_job", "outputs", "scope_or_blocker"))
        writer.writerows(rows)
    atomic_json(REPORTS / "experiment_dependencies.json",
                {stage["name"]: stage.get("depends_on", []) for stage in read_plan(config).values()})
    return rows


def factorial_table():
    config = json.loads((ROOT / "configs/extension_v1/protocol.json").read_text())
    matrix = {}
    contrasts = {}
    pairs = [tuple(pair) for pair in config["contrasts"]]
    for learner in config["learners"]:
        per_seed = []
        paired = {pair: [] for pair in pairs}
        for seed in config["seeds"]:
            root = OUT / "factorial" / str(seed) / learner
            marker = root / "complete.json"
            if not marker.is_file():
                break
            run = json.loads(marker.read_text())
            if set(run["cells"]) != set(config["representations"]):
                raise ValueError(f"Incomplete factorial cell list in {marker}")
            values = {}
            for method, expected in run["cells"].items():
                path = root / f"{method}.parquet"
                if file_digest(path) != expected:
                    raise ValueError(f"Corrupt factorial predictions {path}")
                values[method] = get(str((root / f"{method}.json").relative_to(OUT)))["test"]["macro_f1"]
            saved = {(row["a"], row["b"]): row for row in run["contrasts"]}
            if set(saved) != set(pairs) or len(saved) != len(run["contrasts"]):
                raise ValueError(f"Unexpected contrast set in {marker}")
            for (a, b), row in saved.items():
                if (row["seed"] != seed or row["replicates"] != config["bootstrap_replicates"]
                    or not np.isclose(row["delta_macro_f1"], values[a] - values[b])):
                    raise ValueError(f"Contrast does not match its saved scores in {marker}")
                paired[a, b].append(row)
            per_seed.append(values)
        if len(per_seed) == len(config["seeds"]):
            matrix[learner] = {method: mean(seed[method] for seed in per_seed)
                               for method in config["representations"]}
            contrasts[learner] = paired
    if not matrix:
        return
    rows = [("Representation", *(LEARNER_LABELS[name] for name in matrix))]
    rows.extend((name.replace("_", " "), *(f"{values[name]:.3f}" for values in matrix.values()))
                for name in config["representations"])
    (TABLES / "factorial.tex").write_text(
        r"\begin{tabular}{l" + "r" * len(matrix) + "}\n"
        + "\\toprule\n" + " & ".join(rows[0]) + r" \\" + "\n\\midrule\n"
        + "".join(" & ".join(item) + r" \\" + "\n" for item in rows[1:])
        + "\\bottomrule\n\\end{tabular}\n")
    factorial_contrasts(contrasts, pairs, config["seeds"])


def factorial_contrasts(contrasts, pairs, seeds):
    rows = []
    for learner, comparisons in contrasts.items():
        for pair, estimates in comparisons.items():
            rows.append((LEARNER_LABELS[learner], CONTRAST_LABELS[pair],
                         f"{mean(row['delta_macro_f1'] for row in estimates):+.4f}",
                         f"{mean(row['heldout_log_loss_reduction_nats'] for row in estimates):+.4f}",
                         sum(row["lower_95"] > 0 for row in estimates),
                         sum(row["upper_95"] < 0 for row in estimates)))
    tabular("factorial_contrasts.tex", rows)

    fig, axes = plt.subplots(1, len(pairs), figsize=(8.0, 3.4), sharey=True, layout="constrained")
    centers = np.arange(len(contrasts))
    shifts = np.linspace(-.30, .30, len(seeds))
    colors = plt.get_cmap("cividis")(np.linspace(.05, .85, len(seeds)))
    for ax, pair in zip(axes, pairs):
        ax.axvline(0, color="#555555", linewidth=.8)
        for center, comparisons in zip(centers, contrasts.values()):
            for shift, color, row in zip(shifts, colors, comparisons[pair]):
                y = center + shift
                ax.hlines(y, row["lower_95"], row["upper_95"], color=color, linewidth=1.2)
                ax.plot(row["delta_macro_f1"], y, "o", color=color, markersize=3,
                        label=str(row["seed"]) if center == 0 else None)
        ax.set_title(CONTRAST_LABELS[pair], fontsize=9)
        ax.set_xlabel("Difference in macro-F1", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.set_yticks(centers, [LEARNER_LABELS[learner] for learner in contrasts])
        ax.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Split seed", loc="outside lower center",
               ncols=len(seeds), fontsize=7, title_fontsize=7)
    for suffix, dpi in (("pdf", None), ("png", 300)):
        fig.savefig(FIGURES / f"factorial_contrasts.{suffix}", dpi=dpi)
    plt.close(fig)


def hybrid_table():
    rows = []
    for model in ("graphcodebert", "unixcoder"):
        path = OUT / "hybrid_pilot" / model / "complete.json"
        if not path.is_file():
            continue
        seeds = json.loads(path.read_text())["results"]
        for seed, record in seeds.items():
            if file_digest(path.parent / f"{seed}.parquet") != record["prediction_sha256"]:
                raise ValueError(f"Hybrid prediction checksum mismatch at {path.parent}/{seed}")
        for method in next(iter(seeds.values()))["metrics"]:
            scores = [item["metrics"][method] for item in seeds.values()]
            rows.append((model, method.replace("_", " "),
                         f"{mean(row['macro_f1'] for row in scores):.3f}",
                         f"{mean(row['log_loss'] for row in scores):.3f}",
                         f"{mean(row['test_coverage'] for row in scores):.3f}"))
    if rows:
        tabular("hybrid_pilot.tex", rows)


def decoder_tables():
    decoders, profiles = {}, {}
    pilot = json.loads((ROOT / "configs/extension_v1/hybrid_pilot.json").read_text())
    for model in DECODER_LABELS:
        path = OUT / "hybrid_pilot" / model / "complete.json"
        if not path.is_file():
            continue
        result = json.loads(path.read_text())
        seeds = result["results"]
        if set(seeds) != set(map(str, pilot["split_seeds"])) or any(
                file_digest(path.parent / f"{seed}.parquet") != record["prediction_sha256"]
                for seed, record in seeds.items()):
            raise ValueError(f"Invalid pilot predictions in {path}")
        config_hash = file_digest(ROOT / "configs/extension_v1/gpu_workloads" / f"{model}.json")
        receipt_path = OUT / "decoder" / config_hash / "complete.json"
        receipt = json.loads(receipt_path.read_text())
        identity = result["identity"]
        if (identity["embedding_sha256"] != file_digest(receipt_path)
                or receipt["identity"]["config_sha256"] != config_hash
                or receipt["rows"] != pilot["sample_rows"]):
            raise ValueError(f"Decoder receipt mismatch in {receipt_path}")
        decoders[model] = (path, result, receipt_path, receipt)
        path = OUT / "decoder_profile" / DECODER_PROFILE_JOB / f"{model}.json"
        if path.is_file():
            profile = json.loads(path.read_text())
            if (profile["config_sha256"] != config_hash
                    or profile["source_sha256"] != receipt["identity"]["source_sha256"]):
                raise ValueError(f"Profile does not match decoder input in {path}")
            profiles[model] = (path, profile)
    if len(decoders) == len(DECODER_LABELS):
        methods = (
            ("before", "Before"), ("after", "After"), ("signed", "Signed difference"),
            ("absolute", "Absolute difference"), ("product", "Elementwise product"),
            ("endpoints", "Concatenated endpoints"), ("static_l5", "L5 alone"),
            ("static_hybrid", "Signed + L5"), ("noise_hybrid", "Signed + noise"),
            ("length_hybrid", "Signed + length"), ("signed_pca", "Signed (45D PCA)"),
            ("static_hybrid_pca", "Signed + L5 (45D PCA)"),
        )
        tabular("decoder_pilot.tex", [
            (label, *(f"{mean(seed['metrics'][method][metric] for seed in entry[1]['results'].values()):.4f}"
                      for entry in decoders.values() for metric in ("macro_f1", "log_loss")))
            for method, label in methods
        ])
    if len(profiles) == len(DECODER_LABELS):
        shared = ("endpoint_keys_sha256", "source_sha256", "endpoints", "max_length", "batch_size", "gpu", "torch")
        if len({tuple(record[key] for key in shared) for _, record in profiles.values()}) != 1:
            raise ValueError("Decoder profile measurements are not matched")
        tabular("decoder_profile.tex", [
            (DECODER_LABELS[model], f"{record['median_endpoint_latency_ms']:.1f}",
             f"{record['p95_endpoint_latency_ms']:.1f}", f"{record['median_endpoints_per_second']:.1f}",
             f"{record['peak_allocated_gpu_bytes'] / 2**30:.2f}")
            for model, (_, record) in profiles.items()
        ])
    return decoders, profiles


def normalization_table():
    path = OUT / "normalization_pilot.json"
    if not path.is_file():
        return
    report = get(path.name)
    if file_digest(path.with_suffix(".parquet")) != report["predictions_sha256"]:
        raise ValueError("Normalization pilot prediction checksum mismatch")
    rows = []
    for language, row in sorted(report["results"].items()):
        if row["status"] == "evaluated":
            scores = [f"{value['macro_f1']:.3f}" for value in row["conditions"].values()]
            rows.append((language, row["test"], *scores))
    tabular("normalization_pilot.tex", rows)


def run():
    for directory in TABLES, FIGURES:
        directory.mkdir(exist_ok=True, parents=True)
    history, behavior, retrieval = (get(name) for name in
                                    ("historical_audit.json", "behavioral.json", "authored_retrieval.json"))
    tabular("baseline.tex", [(method.replace("_", r"\_"), f"{value:.4f}")
                              for method, value in history["static_macro_f1"].items()])
    tabular("labels.tex", [(name.replace(" -> ", r" $\to$ "), f"{count:,}")
                            for name, count in history["cohort"]["labels"].items()])
    tabular("authored.tex", [(name.capitalize(), f"{value:.3f}",
                             f"{mean(row['mrr'] for row in retrieval['results'] if row['method'] == name):.3f}")
                            for name, value in behavior["auc"].items()])
    create_figures(retrieval)
    if (OUT / "collisions.json").is_file():
        collision = get("collisions.json")
        extraction = get("static/complete.json")
        if collision["static_receipt_sha256"] != file_digest(OUT / "static/complete.json") or extraction["rows"] != history["cohort"]["rows"]:
            raise ValueError("Collision evidence does not match completed cohort extraction")
        forms = ("signed", "absolute", "local", "legacy_full", "legacy_relational", "legacy_dependency",
                 "l0", "l1", "l2", "l3", "l4", "l5")
        tabular("collision.tex", [(name.replace("_", r"\_"), f"{item['mixed_groups']:,}",
                  f"{item['rows_in_mixed_groups']:,}", f"{item['empirical_error_floor']:.4f}")
                  for name in forms for item in (collision["representation"][name]["all"],)])
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.5), layout="constrained")
        paths = [("l0", "l1", "l2", "l3", "l4", "l5"),
                 ("legacy_full", "legacy_relational", "legacy_dependency")]
        for ax, path, name in zip(axes, paths, ("Cumulative ladder", "Legacy enrichment")):
            values = [collision["representation"][form]["all"]["empirical_error_floor"] for form in path]
            labels = [x.upper() for x in path] if name == "Cumulative ladder" else ["Full", "+ roles", "+ dependencies"]
            ax.bar(labels, values, color="#196a83")
            ax.set_title(name)
            ax.set_ylim(0, .20)
            ax.set_ylabel("Empirical accuracy error floor")
            ax.grid(axis="y", alpha=.2)
        for suffix, dpi in (("pdf", None), ("png", 300)):
            fig.savefig(FIGURES / f"collision_floor.{suffix}", dpi=dpi)
        plt.close(fig)
    update_experiment_matrix(*decoder_tables())
    factorial_table()
    hybrid_table()
    normalization_table()


if __name__ == "__main__":
    run()
