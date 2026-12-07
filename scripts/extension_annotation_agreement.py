"""Score independent label records once two reviewer files are supplied."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score


def load(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({row["reviewer_id"] for row in rows}) != 1 or not rows[0]["reviewer_id"].strip():
        raise ValueError("Each file requires one nonempty reviewer identifier")
    values = {}
    for row in rows:
        case = row["review_id"]
        labels = json.loads(row["event_labels"])
        if (case in values or row["decision"] not in {"scorable", "abstain"}
            or not isinstance(labels, list) or any(not isinstance(label, str) or not label for label in labels)
            or row["decision"] == "abstain" and labels):
            raise ValueError(f"Invalid or duplicated annotation record for {case}")
        values[case] = set(labels) if row["decision"] == "scorable" else None
    return rows[0]["reviewer_id"], values


def compare(first, second, sample):
    aid, a = load(first)
    bid, b = load(second)
    with sample.open(newline="") as stream:
        expected = {row["review_id"] for row in csv.DictReader(stream)}
    if aid == bid or a.keys() != expected or b.keys() != expected:
        raise ValueError("Require two reviewer identities and complete frozen-sample coverage")
    pairs = [(a[key], b[key]) for key in sorted(expected) if a[key] is not None and b[key] is not None]
    report = {"cases": len(expected), "jointly_scorable": len(pairs),
              "abstentions": [list(a.values()).count(None), list(b.values()).count(None)],
              "exact_set_agreement": sum(x == y for x, y in pairs) / len(pairs) if pairs else None,
              "kappa_by_label": {}}
    labels = set().union(*(x | y for x, y in pairs))
    for label in sorted(labels):
        x = [label in left for left, _ in pairs]
        y = [label in right for _, right in pairs]
        kappa = cohen_kappa_score(x, y, labels=[False, True]) if len(set(x + y)) == 2 else None
        report["kappa_by_label"][label] = float(kappa) if kappa is not None and np.isfinite(kappa) else None
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviewer_a", type=Path)
    parser.add_argument("reviewer_b", type=Path)
    parser.add_argument("--sample", type=Path, default=Path("data/processed/annotation_sample.csv"))
    options = parser.parse_args()
    print(json.dumps(compare(options.reviewer_a, options.reviewer_b, options.sample), indent=2))
