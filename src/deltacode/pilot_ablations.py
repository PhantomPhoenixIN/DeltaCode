"""Exploratory CodeNet ablations and unseen-language/problem splits."""
from collections import defaultdict
import json
import os

import numpy as np
import pyarrow.parquet as pq
from joblib import Parallel, delayed, parallel_config
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .codenet import SEEDS
from .pbs import ROOT, atomic_json
from .quixbugs import write_csv
from .representation import FEATURES, KINDS, local_vector, represent


def fit(train, test, X, labels):
    if len(set(labels[train])) < 2 or not len(test):
        return None
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=1000, class_weight="balanced"))
    model.fit(X[train], labels[train])
    inferred = model.predict(X[test])
    return f1_score(labels[test], inferred, average="macro")


def run_seed(seed, signals, labels, groups, languages):
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=seed)
                       .split(labels, groups=groups))
    all_features = signals["full"]
    families = defaultdict(list)
    names = [f"{kind}:{prop}" for kind in ("signed", "relative", "old", "new") for prop in FEATURES]
    for index, name in enumerate(names):
        _, prop = name.split(":")
        family = ("syntax_structure" if prop in KINDS else "contextual_operator"
                  if prop.endswith("_operator") else "operator_spelling")
        families[family].append(index)
    results = []

    def measure(section, case, matrix, learning=train, testing=test):
        score = fit(learning, testing, matrix, labels)
        results.append(dict(seed=seed, section=section, case=case, train=len(learning),
                            test=len(testing), macro_f1="" if score is None else score,
                            status="NOT_APPLICABLE" if score is None else "COMPLETED"))

    for name, design in signals.items():
        measure("directionality_localization", name, design)
    all_indices = np.arange(all_features.shape[1])
    for family, indices in families.items():
        measure("family_only", family, all_features[:, indices])
        measure("family_omission", family, all_features[:, np.setdiff1d(all_indices, indices)])
    if seed in SEEDS[:3]:
        for index, name in enumerate(names):
            if np.ptp(all_features[train, index]) > 0:
                measure("individual_omission", name, all_features[:, all_indices != index])
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(all_indices)
    for fraction in (.1, .2, .4, .6, .8):
        retained = sorted(permutation[int(len(permutation)*fraction):])
        measure("missing_evidence_retrain", str(fraction), all_features[:, retained])
    shuffled = rng.permutation(np.unique(groups[train]))
    for fraction in (.01, .05, .1, .25, .5, .75, 1.):
        chosen = shuffled[:max(1, int(np.ceil(len(shuffled)*fraction)))]
        selected = train[np.isin(groups[train], chosen)]
        for method in ("full", "length"):
            measure("training_size", f"{method}:{fraction}", signals[method], selected)
    for language in sorted(set(languages)):
        novel_train = train[languages[train] != language]
        novel_test = test[languages[test] == language]
        for method in ("full", "signed", "length"):
            measure("lolo_b_pilot", f"{language}:{method}", signals[method], novel_train, novel_test)
    return results


def run():
    root = ROOT / "results/codenet_pilot"
    rows = pq.read_table(root / "samples.parquet").to_pylist()
    vectors = defaultdict(list)
    for row in rows:
        evidence = represent(row["program_before"], row["program_after"], row["language_before"])
        signed = list(evidence["signed"].values())
        relative = list(evidence["relative"].values())
        local = list(local_vector(evidence["events"]).values())
        length = [len(evidence[side + "_tokens"]) for side in ("before", "after")]
        for method, vector in {
            "full": signed + relative + local, "signed": signed, "absolute": np.abs(signed),
            "relative": relative, "local": local, "length": length + [length[1] - length[0]],
        }.items():
            vectors[method].append(vector)
    signals = {key: np.asarray(values) for key, values in vectors.items()}
    labels = np.array([row["label_value"] for row in rows])
    groups = np.array([row["split_group_id"] for row in rows])
    languages = np.array([row["language_before"] for row in rows])
    workers = min(5, len(os.sched_getaffinity(0)))
    with parallel_config(backend="loky", inner_max_num_threads=1):
        batches = Parallel(n_jobs=workers)(
            delayed(run_seed)(seed, signals, labels, groups, languages) for seed in SEEDS)
    summary = [row for batch in batches for row in batch]
    write_csv(root / "exploratory_ablations.csv", summary)
    atomic_json(root / "exploratory_ablations.json", {"scope": "engineering_pilot", "rows": len(summary),
                                                     "seeds": SEEDS, "workers": workers})
    print(json.dumps({"rows": len(summary), "workers": workers}), flush=True)


if __name__ == "__main__":
    run()
