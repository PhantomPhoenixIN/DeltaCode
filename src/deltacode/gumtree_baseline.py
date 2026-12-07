"""Use actual GumTree JDT edit scripts on the complete eligible Java stratum."""
import base64
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .codenet import SEEDS
from .codenet_cohort import OUT
from .codenet_confirm import CLASSES, metric
from .pbs import ROOT, atomic_json
from .quixbugs import write_csv


def extract():
    path = OUT / "gumtree"
    path.mkdir(exist_ok=True)
    output = path / "actions.tsv"
    if output.exists():
        return
    source = pq.ParquetFile(OUT / "cohort.parquet")
    jar = ROOT / "cache/gumtree_download/gumtree-3.0.0/lib/gumtree.jar"
    classes = ROOT / "cache/gumtree_classes"
    with tempfile.TemporaryFile(mode="w+t") as payload:
        for batch in source.iter_batches(columns=[
            "sample_id", "program_before", "program_after", "language_before"]):
            for row in batch.to_pylist():
                if row["language_before"] != "java":
                    continue
                fields = [row["sample_id"], *(base64.b64encode(row[k].encode()).decode()
                          for k in ("program_before", "program_after"))]
                payload.write("\t".join(fields) + "\n")
        payload.seek(0)
        tmp = path / "actions.partial"
        with tmp.open("w") as stream:
            subprocess.run(["/usr/lib/jvm/java-11/bin/java", "-XX:ActiveProcessorCount=1",
                            "-Xmx2g", "-cp", f"{jar}:{classes}", "BatchDiff"],
                           stdin=payload, stdout=stream, check=True)
        tmp.replace(output)


def evaluate():
    path = OUT / "gumtree"
    actions, excluded = {}, []
    for row in (path / "actions.tsv").read_text().splitlines():
        identifier, *items = row.split("\t")
        if items[0] == "ERROR":
            excluded.append(dict(sample_id=identifier, reason=items[1]))
            continue
        if len(items) != 6 or identifier in actions:
            raise ValueError("Malformed GumTree action count row")
        actions[identifier] = [int(item) for item in items]
    source = pq.read_table(OUT / "cohort.parquet",
                           columns=["sample_id", "label_value", "vector", "lengths"]).to_pylist()
    matching = [row for row in source if row["sample_id"] in actions]
    if not matching:
        raise ValueError("No Java edit action data")
    ids = [row["sample_id"] for row in matching]
    y = np.asarray([CLASSES.index(row["label_value"]) for row in matching])
    methods = {"gumtree_3_jdt": np.asarray([actions[key] for key in ids]),
               "full": np.asarray([row["vector"] for row in matching]),
               "length": np.asarray([row["lengths"] for row in matching])}
    metrics, predictions = [], []
    for seed in SEEDS:
        table = pq.read_table(OUT / str(seed) / "splits.parquet").to_pydict()
        membership = dict(zip(table["sample_id"], table["partition"]))
        parts = np.array([membership[key] for key in ids])
        train, test = (np.flatnonzero(parts == i) for i in (0, 2))
        for name, design in methods.items():
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000,
                                                                       class_weight="balanced"))
            model.fit(design[train], y[train])
            predicted = model.predict(design[test])
            metrics.append(dict(seed=seed, method=name, train=len(train), test=len(test),
                                macro_f1=metric(y[test], predicted)))
            predictions.extend(dict(seed=seed, method=name, sample_id=ids[index], actual=y[index],
                                    predicted=value) for index, value in zip(test, predicted))
    write_csv(path / "metrics.csv", metrics)
    write_csv(path / "predictions.csv", predictions)
    if excluded:
        write_csv(path / "exclusions.csv", excluded)
    atomic_json(path / "complete.json", {"eligible": len(actions), "excluded": len(excluded),
                                         "tool": "GumTree 3.0.0 JDT Simplified Chawathe",
                                         "action_types": ["insert-node", "insert-tree", "delete-node",
                                                          "delete-tree", "update-node", "move-tree"]})


if __name__ == "__main__":
    extract()
    evaluate()
