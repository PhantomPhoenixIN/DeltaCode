"""Problem-plus-language holdout on fixed roles and raw residual features."""
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from deltacode.pbs import ROOT, atomic_json, file_digest
from .cohort import CLASSES, OUT, provenance, split_assignment
from .design import matrices
from .evaluate import learner, metrics

CONFIG = ROOT / "configs/extension_v1/normalization_pilot.json"


def run():
    conf = json.loads(CONFIG.read_text())
    index, X = matrices()
    assignment = split_assignment(index, conf["split_seed"])
    sample = np.sort(np.random.default_rng(conf["sample_seed"]).choice(
        len(assignment), conf["rows"], replace=False))
    fold = assignment[sample]
    ids = np.asarray(index["sample_id"])[sample]
    y = np.asarray([CLASSES.index(item) for item in index["label_value"]])[sample]
    language = np.asarray(index["language_before"])[sample]
    names = sorted(set(language))
    raw = X["raw_ast"][sample]
    namespaces = np.column_stack([raw * (language == label)[:, None] for label in names])
    normalized = X["legacy_full"][sample]
    relational = X["legacy_relational"][sample]
    designs = {"namespaced_raw": namespaces, "shared_raw": raw, "legacy_normalized": normalized,
               "shared_relational": relational,
               "shared_relational_with_residual": np.column_stack((relational, namespaces))}
    del X
    reports, predictions = {}, []
    for target in names:
        train = np.flatnonzero((fold == 0) & (language != target))
        test = np.flatnonzero((fold == 2) & (language == target))
        if len(set(y[train])) != len(CLASSES) or not len(test):
            reports[target] = {"status": "insufficient_support", "train": len(train), "test": len(test)}
            continue
        reports[target] = {"status": "evaluated", "train": len(train), "test": len(test), "conditions": {}}
        for name in conf["conditions"]:
            design = designs[name]
            fitted = learner("logistic", conf["split_seed"], {"C": conf["learner"]["C"]})
            fitted.fit(design[train], y[train])
            predicted = fitted.predict(design[test])
            probability = fitted.predict_proba(design[test])
            reports[target]["conditions"][name] = metrics(y[test], predicted, probability)
            predictions.append(pa.table({"sample_id": ids[test], "target_language": [target]*len(test),
                        "method": [name]*len(test), "label": y[test], "prediction": predicted,
                        "probability": probability.tolist()}))
    path = OUT / "normalization_pilot.parquet"
    temporary = path.with_suffix(".partial")
    pq.write_table(pa.concat_tables(predictions), temporary)
    temporary.replace(path)
    atomic_json(OUT / "normalization_pilot.json", {"provenance": provenance(), "results": reports,
                "predictions_sha256": file_digest(path), "config_sha256": file_digest(CONFIG),
                "program_sha256": file_digest(Path(__file__)), "model_revision": "local_fit",
                "static_receipt_sha256": file_digest(OUT / "static/complete.json")})


if __name__ == "__main__":
    run()
