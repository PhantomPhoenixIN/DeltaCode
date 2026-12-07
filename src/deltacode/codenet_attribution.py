"""Exact interventional SHAP values for the frozen linear model's logits."""
from concurrent.futures import ProcessPoolExecutor
import json
import os

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .codenet import SEEDS
from .codenet_confirm import CLASSES
from .codenet_family import COHORT, FEATURE_NAMES
from .pbs import ROOT, atomic_json, file_digest

OUT = COHORT / "linear_attribution"


def run_seed(seed, cohort_digest):
    checkpoint = OUT / f"{seed}.json"
    saved = COHORT / "family_ablation" / f"{seed}.json"
    split_path = COHORT / str(seed) / "splits.parquet"
    identity = {
        "cohort_sha256": cohort_digest,
        "reference_fit_sha256": file_digest(saved),
        "split_sha256": file_digest(split_path),
        "code_sha256": file_digest(ROOT / "src/deltacode/codenet_attribution.py"),
    }
    if checkpoint.is_file():
        previous = json.loads(checkpoint.read_text())
        if previous["identity"] == identity:
            return
    reference = json.loads(saved.read_text())
    if reference["provenance"]["cohort_sha256"] != cohort_digest:
        raise ValueError(f"Seed {seed} H4 checkpoint belongs to another cohort")
    table = pq.read_table(COHORT / "cohort.parquet",
                          columns=["sample_id", "label_value", "language_before", "vector"])
    split = pq.read_table(split_path)
    ids = table["sample_id"].to_pylist()
    if ids != split["sample_id"].to_pylist():
        raise ValueError("Persisted split and cohort rows differ")
    partition = split["partition"].to_numpy()
    train, test = (np.flatnonzero(partition == p) for p in (0, 2))
    design = table["vector"].combine_chunks().values.to_numpy().reshape(-1, len(FEATURE_NAMES))
    labels = np.array([CLASSES.index(value) for value in table["label_value"].to_pylist()])
    strength = reference["models"]["full"]["C"]
    with threadpool_limits(1):
        scaler, estimator = make_pipeline(
            StandardScaler(), LogisticRegression(C=strength, max_iter=1200, class_weight="balanced")
        ).fit(design[train], labels[train]).steps
        scaler, estimator = scaler[1], estimator[1]
        scaled = scaler.transform(design[test])
        reproduced = estimator.predict(scaled)
        expected = reference["test_predictions"]
        if ([ids[i] for i in test] != expected["sample_id"]
                or not np.array_equal(labels[test], expected["actual"])
                or not np.array_equal(reproduced, expected["full"])):
            raise ValueError(f"Seed {seed} failed to reproduce held-out H4 predictions")
        centered = scaled - scaler.transform(scaler.mean_[None, :])
        logits = estimator.decision_function(scaled)
        intercept = estimator.intercept_
        reconstructed = centered @ estimator.coef_.T + intercept
        residual = float(np.max(np.abs(logits - reconstructed)))
        if not np.allclose(logits, reconstructed, atol=1e-8, rtol=1e-8):
            raise ValueError(f"Seed {seed} failed SHAP logit additivity")
    languages = np.array(table["language_before"].to_pylist())[test]
    attribution = {}
    for language in ("all", *sorted(set(languages))):
        subset = centered if language == "all" else centered[languages == language]
        # For an independently marginalized linear logit, phi_j = beta_j * (x_j - E_train[x_j]).
        attribution[language] = {
            "test_rows": len(subset),
            "mean_absolute_by_class_feature":
                (np.abs(estimator.coef_) * np.abs(subset).mean(axis=0)).tolist(),
            "mean_signed_by_class_feature": (estimator.coef_ * subset.mean(axis=0)).tolist(),
        }
    atomic_json(checkpoint, {
        "seed": seed, "identity": identity, "C": strength, "intercept": intercept.tolist(),
        "coefficient_standardized": estimator.coef_.tolist(),
        "training_background_mean": scaler.mean_.tolist(), "training_scale": scaler.scale_.tolist(),
        "max_absolute_logit_residual": residual, "attributions": attribution,
    })
    print(f"seed={seed} train={len(train)} test={len(test)} additive_residual={residual}", flush=True)


def run():
    OUT.mkdir(exist_ok=True)
    cohort_digest = file_digest(COHORT / "cohort.parquet")
    workers = int(os.getenv("DELTACODE_ATTRIBUTION_WORKERS", "1"))
    print(f"cohort={COHORT} sha256={cohort_digest} workers={workers} seeds={SEEDS}", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run_seed, SEEDS, [cohort_digest] * len(SEEDS)))
    runs = [json.loads((OUT / f"{seed}.json").read_text()) for seed in SEEDS]
    values = np.mean([row["attributions"]["all"]["mean_absolute_by_class_feature"]
                      for row in runs], axis=(0, 1))
    atomic_json(OUT / "evaluation.json", {
        "method": "exact interventional SHAP for class logits with empirical training feature means",
        "seeds": SEEDS, "classes": CLASSES, "features": FEATURE_NAMES,
        "macro_class_mean_absolute_by_feature": dict(zip(FEATURE_NAMES, values.tolist(), strict=True)),
    })
    print(f"RUN_STATUS=SUCCESS path={OUT / 'evaluation.json'}", flush=True)


if __name__ == "__main__":
    run()
