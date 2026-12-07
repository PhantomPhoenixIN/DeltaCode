"""Project-disjoint follow-up for SWE-bench recorded test outcomes."""
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .pbs import ROOT, atomic_json, file_digest
from .swe_lomo import collect, extract, group_candidates, retryable

OUT = ROOT / "results/swe_lomo_recovery"


def run():
    recovery = OUT / "evaluation.json"
    if not recovery.is_file():
        raise ValueError("Verified SWE-bench reconstruction must finish first")
    outcomes = [extract(item) for item in collect()]
    if any(retryable(row) for row in outcomes):
        raise ValueError("Unresolved transport failure")
    unique, groups = group_candidates([row for row in outcomes if "exclusion" not in row])
    labels = np.array([row["label"] for row in unique])
    repos = np.array([row["repo"] for row in unique])
    measures, predictions = [], []
    vector = np.array([row["vector"] for row in unique])
    signed = vector[:, :45]
    designs = {"full": vector, "signed": signed, "absolute": abs(signed),
               "length": np.array([row["size"] for row in unique])}
    for repo in sorted(set(repos)):
        test = repos == repo
        train = (~test) & (~np.isin(groups, groups[test]))
        support = {
            "train": np.bincount(labels[train], minlength=2).tolist(),
            "test": np.bincount(labels[test], minlength=2).tolist(),
        }
        entry = {"repository": repo, "class_support": support}
        if any(sum(counts) < 10 or min(counts) == 0 for counts in support.values()):
            measures.append({**entry, "status": "insufficient_outcome_support"})
            continue
        for method, design in designs.items():
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
            model.fit(design[train], labels[train])
            scores = model.predict_proba(design[test])[:, 1]
            measures.append({
                **entry, "status": "measured", "method": method,
                "prevalence": float(labels[test].mean()),
                "average_precision": average_precision_score(labels[test], scores),
                "roc_auc": roc_auc_score(labels[test], scores),
                "brier": brier_score_loss(labels[test], scores),
            })
            predictions.extend({
                "repository": repo, "family": unique[i]["family"], "task": unique[i]["task"],
                "group": groups[i], "label": int(labels[i]), "method": method, "score": float(score),
            } for i, score in zip(np.flatnonzero(test), scores, strict=True))
        print(f"project={repo} train={train.sum()} test={test.sum()}", flush=True)
    if not predictions:
        raise ValueError("No eligible project holdouts")
    atomic_json(OUT / "project_holdout.json", {
        "followup": "unseen project and exact-endpoint connected group",
        "outcome": "published test-suite resolution",
        "code_sha256": file_digest(Path(__file__)), "recovery_sha256": file_digest(recovery),
        "unique": len(unique), "projects": dict(Counter(repos.tolist())),
        "metrics": measures, "predictions": predictions,
    })


if __name__ == "__main__":
    run()
