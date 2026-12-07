"""Fit identical linear instruments on four frozen pair reductions."""
import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .codenet import SEEDS
from .pbs import ROOT
from .quixbugs import write_csv


def run():
    root = ROOT / "results"
    rows = pq.read_table(root / "codenet_pilot/samples.parquet", columns=[
        "sample_id", "split_group_id", "label_value", "source_hash_before",
        "source_hash_after"]).to_pylist()
    labels = np.array([row["label_value"] for row in rows])
    groups = np.array([row["split_group_id"] for row in rows])
    summaries, predictions = [], []
    for length in (256, 512):
        with np.load(root / f"codebert_pilot_{length}.npz") as archive:
            hashes = dict(zip(archive["keys"], archive["embeddings"]))
        old = np.stack([hashes[row["source_hash_before"]] for row in rows])
        new = np.stack([hashes[row["source_hash_after"]] for row in rows])
        designs = {"signed": new-old, "absolute": np.abs(new-old),
                   "product": old*new, "concatenation": np.column_stack([old, new])}
        for seed in SEEDS:
            train, test = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
                               .split(labels, groups=groups))
            for method, design in designs.items():
                model = make_pipeline(StandardScaler(),
                                      LogisticRegression(max_iter=2000, class_weight="balanced"))
                model.fit(design[train], labels[train])
                inferred = model.predict(design[test])
                summaries.append(dict(length=length, method=method, seed=seed,
                                      macro_f1=f1_score(labels[test], inferred, average="macro"),
                                      train=len(train), test=len(test)))
                predictions.extend(dict(length=length, method=method, seed=seed,
                                        sample_id=rows[index]["sample_id"], group=groups[index],
                                        label=labels[index], prediction=value)
                                   for index, value in zip(test, inferred))
    write_csv(root / "codebert_pilot_metrics.csv", summaries)
    write_csv(root / "codebert_pilot_predictions.csv", predictions)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
