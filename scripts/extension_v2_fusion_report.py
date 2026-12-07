"""Reconcile the full fusion campaign from checksum-verified PBS outputs."""
import csv
import json

from deltacode.pbs import ROOT, atomic_json, file_digest

CONFIG = ROOT / "configs/extension_v2/full_fusion.json"
OUTPUT = ROOT / "results/extension_v2"
CAMPAIGN = OUTPUT / "full_fusion"


def csv_output(name, rows):
    path = OUTPUT / name
    temporary = path.with_suffix(".partial")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main():
    config = json.loads(CONFIG.read_text())
    rows, effects, statuses = [], [], {}
    for encoder in config["encoders"]:
        directory = CAMPAIGN / encoder
        complete = directory / "complete.json"
        if not complete.is_file():
            statuses[encoder] = {"status": "INCOMPLETE",
                                 "folds_with_partial_receipts": sum((directory / str(seed) / "complete.json").is_file()
                                                                   for seed in config["split_seeds"])}
            continue
        pointer = json.loads(complete.read_text())
        if set(pointer["folds"]) != set(map(str, config["split_seeds"])):
            raise ValueError(f"Unexpected fold coverage for {encoder}")
        for seed, digest in pointer["folds"].items():
            marker = directory / seed / "complete.json"
            if file_digest(marker) != digest:
                raise ValueError(f"Invalid fold receipt {marker}")
            fold = json.loads(marker.read_text())
            if fold["identity"]["plan_sha256"] != file_digest(CONFIG) or set(fold["cells"]) != set(config["methods"]):
                raise ValueError(f"Unexpected fusion protocol or cell list {marker}")
            for method, sha in fold["cells"].items():
                cell = json.loads((marker.parent / f"{method}.json").read_text())
                if cell["identity"] != fold["identity"] or cell["prediction_sha256"] != sha or file_digest(ROOT / cell["prediction_path"]) != sha:
                    raise ValueError(f"Unverified fusion cell {encoder}/{seed}/{method}")
                metrics = cell["metrics"]
                rows.append({"encoder": encoder, "seed": seed, "method": method,
                             "features": cell["features"], "test_rows": fold["support"][2],
                             "macro_f1": metrics["macro_f1"], "log_loss": metrics["log_loss"],
                             "brier": metrics["brier"], "accuracy": metrics["accuracy"],
                             "pbs_job": pointer["pbs_job"], "receipt": str(marker.relative_to(ROOT))})
            effects.extend({"encoder": encoder, **row, "receipt": str(marker.relative_to(ROOT))}
                           for row in fold["contrasts"])
        statuses[encoder] = {"status": "COMPLETED", "pbs_job": pointer["pbs_job"], "folds": len(pointer["folds"])}
    if rows:
        csv_output("fusion_results.csv", rows)
        csv_output("fusion_contrasts.csv", effects)
    atomic_json(CAMPAIGN / "report_status.json", statuses)
    print(json.dumps(statuses, indent=2))


if __name__ == "__main__":
    main()
