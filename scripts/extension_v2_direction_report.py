"""Validate all directional grid receipts and export split-level results."""
import csv
import json
from pathlib import Path
from statistics import mean

from deltacode.pbs import ROOT, file_digest

OUT = ROOT / "results/extension_v2"
CONFIG = ROOT / "configs/extension_v2/direction_grid.json"


def write_csv(destination, rows):
    temporary = destination.with_suffix(".partial")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(destination)


def main():
    config = json.loads(CONFIG.read_text())
    methods = set(config["new_methods"] + config["archived_methods"])
    summary, contrasts = [], []
    for seed in config["split_seeds"]:
        path = OUT / "direction_grid" / str(seed) / "complete.json"
        record = json.loads(path.read_text())
        if record["identity"]["config_sha256"] != file_digest(CONFIG) or set(record["models"]) != methods:
            raise ValueError(f"Inconsistent direction grid receipt {path}")
        for name, model in record["models"].items():
            if file_digest(ROOT / model["prediction_path"]) != model["prediction_sha256"]:
                raise ValueError(f"Prediction checksum mismatch for {seed} {name}")
            summary.append({"split_seed": seed, "learner": config["learner"], "representation": name,
                            "dimensions": model["features"], "test_rows": record["support"][2],
                            "macro_f1": model["metrics"]["macro_f1"], "log_loss": model["metrics"]["log_loss"],
                            "provenance": "archive" if name in config["archived_methods"] else "new_fit",
                            "prediction_path": model["prediction_path"], "receipt": str(path.relative_to(ROOT))})
        for comparison in record["contrasts"]:
            if comparison["replicates"] != config["bootstrap_replicates"]:
                raise ValueError("Unexpected paired bootstrap budget")
            contrasts.append({"split_seed": seed, "learner": config["learner"], "receipt": str(path.relative_to(ROOT)),
                              **{k: v for k, v in comparison.items() if k != "seed"}})
    write_csv(OUT / "directional_analysis.csv", summary)
    write_csv(OUT / "directional_contrasts.csv", contrasts)
    for a, b in config["contrasts"]:
        rows = [row for row in contrasts if (row["a"], row["b"]) == (a, b)]
        above = sum(row["lower_95"] > 0 for row in rows)
        below = sum(row["upper_95"] < 0 for row in rows)
        print(f"{a} vs {b}: mean ΔF1={mean(row['delta_macro_f1'] for row in rows):+.5f}, "
              f"{above} above and {below} below zero, "
              f"mean log-loss gain={mean(row['gain_nats_per_example'] for row in rows):+.5f}")


if __name__ == "__main__":
    main()
