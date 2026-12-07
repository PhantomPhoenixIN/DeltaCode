"""Verify and export omitted archived controls from the CodeNet v2 study."""
import csv
import json

import numpy as np

from deltacode.codenet_confirm import metric
from deltacode.extension_v1.cohort import CLASSES, HISTORICAL, SEEDS, load_index, split_assignment
from deltacode.pbs import ROOT

OUTPUT = ROOT / "results/extension_v2"


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def export(name, rows):
    with (OUTPUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    index = load_index()
    labels = np.asarray([CLASSES.index(label) for label in index["label_value"]])
    saved_labels = dict(zip(index["sample_id"], labels))
    lexical = []
    for seed in SEEDS:
        assignment = split_assignment(index, seed)
        expected = {sample for i, sample in enumerate(index["sample_id"]) if assignment[i] == 2}
        root = HISTORICAL / "lexical"
        for row in records(root / f"{seed}_metrics.csv"):
            file = root / f"{seed}_{row['method']}.csv"
            predictions = records(file)
            ids = [item["sample_id"] for item in predictions]
            observed = [int(item["actual"]) for item in predictions]
            if set(ids) != expected or len(ids) != len(expected) or observed != [saved_labels[i] for i in ids]:
                raise ValueError(f"Lexical held-out alignment mismatch in {file}")
            macro_f1 = metric(observed, [int(item["predicted"]) for item in predictions])
            if not np.isclose(macro_f1, float(row["macro_f1"])):
                raise ValueError(f"Historical lexical metric mismatch in {file}")
            lexical.append({**row, "macro_f1": macro_f1, "source": str(file.relative_to(ROOT))})
    export("lexical_controls.csv", lexical)

    temporal = []
    for year in (2018, 2019, 2020):
        path = HISTORICAL / "temporal" / f"{year}.json"
        window = json.loads(path.read_text())
        predictions = window["test_predictions"]
        labels = predictions["actual"]
        ids = predictions["sample_id"]
        if len(set(ids)) != window["test"] or labels != [saved_labels[i] for i in ids]:
            raise ValueError(f"Temporal held-out alignment mismatch in {path}")
        for name, archived in window["metrics"].items():
            macro_f1 = metric(labels, predictions[name])
            if not np.isclose(macro_f1, archived):
                raise ValueError(f"Historical temporal metric mismatch in {path}, {name}")
            temporal.append({key: window[key] for key in ("year", "train", "test", "withheld")} |
                            {"method": name, "macro_f1": macro_f1, "source": str(path.relative_to(ROOT))})
    export("temporal_results.csv", temporal)

    path = HISTORICAL / "equal_dimension/evaluation.json"
    arms = json.loads(path.read_text())["methods"]
    rows = [{"method": method, **row, "source": str(path.relative_to(ROOT))}
            for method, trials in arms.items() for row in trials]
    export("dimension_matched_results.csv", rows)

    path = HISTORICAL / "calibration/calibration_results.csv"
    export("calibration_results.csv", [{**row, "source": str(path.relative_to(ROOT))} for row in records(path)])

    path = ROOT / "results/swe_lomo_recovery/project_holdout.json"
    audit = json.loads(path.read_text())
    rows = []
    for entry in audit["metrics"]:
        if entry["status"] != "measured":
            continue
        train, test = (entry["class_support"][partition] for partition in ("train", "test"))
        if not np.isclose(entry["prevalence"], test[1] / sum(test)):
            raise ValueError("SWE-bench project prevalence inconsistent with support")
        values = {key: entry[key] for key in ("repository", "method", "prevalence", "average_precision", "roc_auc", "brier")}
        rows.append({**values, "train": sum(train), "test": sum(test), "test_resolved": test[1],
                     "outcome": audit["outcome"], "source": str(path.relative_to(ROOT))})
    export("swe_project_results.csv", rows)
    print("Verified archived lexical and temporal predictions and exported additional archived controls.")


if __name__ == "__main__":
    main()
