"""Problem-disjoint language holdouts and chronological replications."""

import argparse
import json

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction import DictVectorizer

from common import DATASET, OUT, PLAN, index_and_folds, write_table
from deltacode.extension_v1.cohort import CLASSES, HISTORICAL
from deltacode.extension_v1.design import matrices
from deltacode.pbs import atomic_json, file_digest
from encoder import endpoints
from lexical import token_documents, vectorizer
from prediction import baselines, join, predict_arm, scaled


def raw_cached():
    coverage = json.loads((HISTORICAL / "transfer/evaluation.json").read_text())["provenance"]
    if coverage["cohort_sha256"] != file_digest(DATASET):
        raise ValueError("Raw-node cache belongs to a different cohort")
    container = HISTORICAL / "transfer" / "-".join(value[:16] for value in coverage.values())
    names = sorted(container.glob("[0-9][0-9][0-9][0-9].json"))
    if not names or [int(path.stem) for path in names] != list(range(len(names))):
        raise ValueError("Raw-node cache shards are incomplete")
    return [row for path in names for row in json.loads(path.read_text())]


def language_design(data, target):
    index, y, before, after, languages, language, train, validation, test = data
    keep = np.array(index["language_before"]) == target
    return (*data[:-3], train[~keep[train]], validation[~keep[validation]], test[keep[test]])


def temporal_design(data, year):
    dates = pq.read_table(DATASET, columns=["sample_id", "timestamp_before", "timestamp_after"]).to_pydict()
    if dates["sample_id"] != data[0]["sample_id"]:
        raise ValueError("Misaligned temporal data")
    names, inverse = np.unique(data[0]["split_group_id"], return_inverse=True)
    start = np.asarray(dates["timestamp_before"], dtype=np.int64)
    end = np.asarray(dates["timestamp_after"], dtype=np.int64)
    earliest = np.full(len(names), np.iinfo(np.int64).max)
    np.minimum.at(earliest, inverse, start)
    cutoff = np.datetime64(f"{year}-01-01T00:00:00", "s").astype(np.int64)
    past = end < cutoff
    test = np.flatnonzero(earliest[inverse] >= cutoff)
    previous = np.unique(names[inverse[past]])
    rng = np.random.default_rng(42)
    validation_mask = past & np.isin(names[inverse], rng.choice(
        previous, size=max(1, len(previous)//5), replace=False))
    return (*data[:-3], np.flatnonzero(past & ~validation_mask), np.flatnonzero(validation_mask), test)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("target", choices=("c", "cpp", "java", "python", "2018", "2019", "2020"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    index, static = matrices()
    data = index_and_folds(args.seed, index)
    target_is_year = args.target.isdigit()
    data = temporal_design(data, args.target) if target_is_year else language_design(data, args.target)
    _, y, _, _, languages, language, train, validation, test = data
    if not len(test) or len(np.unique(y[train])) != 9:
        raise ValueError("No eligible test rows or inadequate training support")
    groups = np.array(index["split_group_id"])
    if any(set(groups[a]) & set(groups[b]) for a,b in ((train,test),(validation,test),(train,validation))):
        raise ValueError("Group leakage in transfer design")
    for prefix in ("source_hash", "normalized_hash"):
        def hashes(rows):
            return {index[f"{prefix}_{side}"][i] for side in ("before","after") for i in rows}
        left, right = hashes(train), hashes(validation)
        if left & right or (left | right) & hashes(test):
            raise ValueError(f"Endpoint leakage: {prefix}")
    folder = OUT / "transfer" / f"{args.target}-{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    atomic_json(folder / "support.json", {"train": len(train), "validation": len(validation),
                "test": len(test), "withheld": len(y) - len(train) - len(validation) - len(test),
                "test_class_support": np.bincount(y[test], minlength=9).tolist(),
                "test_groups": len(set(groups[test])), "features_static_available": len(test),
                "scope": "full eligible historical cohort, independent groups within this fit"})
    for label, name in (("original", "legacy_full"), ("relational", "legacy_relational"),
                        *((f"l{k}",f"l{k}") for k in range(6))):
        predict_arm(folder, data, "code", label, static[name])
    baselines(folder, data)
    if not target_is_year:
        raw = raw_cached()
        if len(raw) != len(y):
            raise ValueError("Wrong raw-node cache row count")
        shared = [{key.split(":", 1)[-1]: value for key,value in row.items()} for row in raw]
        for name, records in [("raw_namespaced", raw), ("raw_shared", shared)]:
            X = DictVectorizer(dtype=np.float64).fit(records[i] for i in train).transform(records)
            predict_arm(folder, data, "code", name, X, prepared=True)
        explicit_language = np.eye(len(languages))[language]
        predict_arm(folder, data, "code", "original_with_language", join(static["legacy_full"], explicit_language))
    signed, _, _, _ = token_documents(index)
    vocabulary = vectorizer(split_tokens=True).fit(signed[i] for i in train)
    lexical = vocabulary.transform(signed)
    del signed
    predict_arm(folder, data, "code", "lexical", lexical, prepared=True)
    predict_arm(folder, data, "code", "lexical_relational",
                join(lexical, scaled(static["legacy_relational"], train)), prepared=True)
    if target_is_year:
        predict_arm(folder, data, "known", "lexical", lexical, prepared=True)
    old, new, _, _ = endpoints("graphcodebert", index)
    signed_encoder = scaled(new - old, train)
    del old, new
    predict_arm(folder, data, "code", "encoder", signed_encoder, prepared=True)
    predict_arm(folder, data, "code", "encoder_l5", join(signed_encoder, scaled(static["l5"], train)), prepared=True)


if __name__ == "__main__":
    main()
