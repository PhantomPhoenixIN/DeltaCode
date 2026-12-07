"""Reanalyze frozen v1 predictions and collision summaries without refitting."""
import csv
import json

import numpy as np
import pyarrow.parquet as pq

from deltacode.extension_v1.cohort import CONFIG, OUT
from deltacode.pbs import ROOT, file_digest

DESTINATION = ROOT / "results/extension_v2"
BOOTSTRAP_SEED = 90412
REPLICATES = 2000
IDENTIFIERS = ["sample_id", "group", "actual"]


def read_prediction(path, expected_hash, epsilon):
    if file_digest(path) != expected_hash:
        raise ValueError(f"Prediction checksum mismatch: {path}")
    table = pq.read_table(path, columns=IDENTIFIERS + ["probability"])
    actual = table["actual"].to_numpy()
    probability = np.asarray(table["probability"].to_pylist())
    if not np.isfinite(probability).all() or not np.allclose(probability.sum(axis=1), 1):
        raise ValueError(f"Invalid probabilities: {path}")
    actual_probability = probability[np.arange(len(actual)), actual]
    losses = -np.log(np.clip(actual_probability, epsilon, 1))
    return table.select(IDENTIFIERS), losses


def interval(groups, delta, rng):
    _, index = np.unique(groups, return_inverse=True)
    sizes = np.bincount(index)
    sums = np.bincount(index, weights=delta)
    boot = []
    for _ in range(REPLICATES // 100):
        draw = rng.integers(len(sizes), size=(100, len(sizes)))
        boot.extend(sums[draw].sum(axis=1) / sizes[draw].sum(axis=1))
    return np.quantile(boot, [0.025, 0.975])


def main():
    config = json.loads(CONFIG.read_text())
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    effects = []
    for seed in config["seeds"]:
        for learner in config["learners"]:
            directory = OUT / "factorial" / str(seed) / learner
            marker_path = directory / "complete.json"
            marker = json.loads(marker_path.read_text())
            archive = {(record["a"], record["b"]): record for record in marker["contrasts"]}
            representations = dict.fromkeys(name for pair in config["contrasts"] for name in pair)
            # Arrow stores the Python-list conversion as doubles. Scikit-learn
            # used float32 for the fitted MLP, and float64 for the other learners.
            epsilon = np.finfo(np.float32 if learner == "mlp" else np.float64).eps
            inputs = {name: read_prediction(directory / f"{name}.parquet", marker["cells"][name], epsilon)
                      for name in representations}
            for enriched, baseline in config["contrasts"]:
                ids, enriched_loss = inputs[enriched]
                baseline_ids, baseline_loss = inputs[baseline]
                if not ids.equals(baseline_ids) or len(ids) != marker["rows"]:
                    raise ValueError("Prediction alignment differs within a paired contrast")
                delta = baseline_loss - enriched_loss
                saved = archive[enriched, baseline]
                if not np.isclose(delta.mean(), saved["heldout_log_loss_reduction_nats"], atol=2e-7, rtol=0):
                    raise ValueError(f"Log-loss gain mismatch: {seed}, {learner}, {enriched} versus {baseline}")
                lo, hi = interval(ids["group"].to_numpy(), delta, rng)
                effects.append((seed, learner, enriched, baseline, len(ids), saved["test_groups"],
                                delta.mean(), lo, hi, epsilon, REPLICATES, BOOTSTRAP_SEED,
                                str(marker_path.relative_to(ROOT)), file_digest(marker_path)))
    data = json.loads((OUT / "collisions.json").read_text())
    if data["static_receipt_sha256"] != file_digest(OUT / "static/complete.json") or data["config_sha256"] != file_digest(CONFIG):
        raise ValueError("Collision summary provenance mismatch")
    for key in data["refinement"]:
        before, after = key.split("->")
        for lang, row in data["representation"][before].items():
            refined = data["representation"][after][lang]
            if (refined["rows"] != row["rows"]
                    or refined["empirical_entropy_bits"] > row["empirical_entropy_bits"] + 1e-12):
                raise ValueError(f"Invalid nested refinement: {key}, {lang}")
    with (DESTINATION / "information_analysis.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("split_seed", "learner", "enriched", "baseline", "rows", "test_groups",
                         "gain_nats_per_example", "lower_95", "upper_95", "probability_floor", "replicates", "bootstrap_seed",
                         "source_receipt", "receipt_sha256"))
        writer.writerows(effects)
    summary = data["representation"]
    fields = list(summary["signed"]["all"])
    with (DESTINATION / "collision_analysis.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["representation", "language", *fields])
        for name, languages in summary.items():
            for language, row in languages.items():
                writer.writerow([name, language, *(row[key] for key in fields)])
    with (DESTINATION / "collision_resolution.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("nested_comparison", "added_groups", "resolved_mixed_label_pairs", "fraction_resolved"))
        for pair, record in data["refinement"].items():
            writer.writerow((pair, record["added_groups"], record["resolved_mixed_label_pairs"], record["fraction_resolved"]))
    print(f"Verified {len(effects)} paired log-loss contrasts and {len(summary)} collision representations")


if __name__ == "__main__":
    main()
