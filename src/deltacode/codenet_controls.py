"""Full-cohort fixed-configuration ablations and learner controls."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import os

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

import numpy as np
import pyarrow.parquet as pq
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .codenet import SEEDS
from .codenet_confirm import CLASSES, metric
from .codenet_cohort import OUT
from .pbs import atomic_json
from .quixbugs import write_csv
from .representation import FEATURES, KINDS


def designs(seed):
    path = OUT / "controls"
    path.mkdir(exist_ok=True)
    output = path / f"{seed}.csv"
    if output.exists():
        return
    data = pq.read_table(OUT / "cohort.parquet", columns=["sample_id", "label_value", "vector", "lengths"])
    split = pq.read_table(OUT / str(seed) / "splits.parquet")
    if data["sample_id"].to_pylist() != split["sample_id"].to_pylist():
        raise ValueError("Cohort order mismatch")
    y = np.asarray([CLASSES.index(label) for label in data["label_value"].to_pylist()])
    groups = np.asarray(split["group"].to_pylist())
    partition = split["partition"].to_numpy()
    train, test = (np.flatnonzero(partition == i) for i in (0, 2))
    X = data["vector"].combine_chunks().values.to_numpy().reshape(-1, 180)
    lengths = data["lengths"].combine_chunks().values.to_numpy().reshape(-1, 3)
    all_columns = np.arange(X.shape[1])
    events = defaultdict(list)
    for i, name in enumerate(FEATURES * 4):
        category = "structure" if name in KINDS else "context" if name.endswith("_operator") else "operator"
        events[category].append(i)
    rng = np.random.default_rng(seed)
    metrics = []

    def evaluate(category, label, matrix, indexes=train, model=None):
        if len(np.unique(y[indexes])) < 2:
            metrics.append(dict(seed=seed, category=category, condition=label, train=len(indexes),
                                test=len(test), macro_f1=None, status="NOT_APPLICABLE"))
            return
        if model is None:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=700,
                                                                       class_weight="balanced"))
        model.fit(matrix[indexes], y[indexes])
        metrics.append(dict(seed=seed, category=category, condition=label, train=len(indexes),
                            test=len(test), macro_f1=metric(y[test], model.predict(matrix[test])),
                            status="COMPLETED"))

    with threadpool_limits(1):
        evaluate("basis", "full", X)
        for family, indexes in events.items():
            evaluate("family_only", family, X[:, indexes])
            evaluate("family_omission", family, X[:, np.setdiff1d(all_columns, indexes)])
        if seed in SEEDS[:3]:
            names = [f"{form}:{name}" for form in ("signed", "relative", "old", "new") for name in FEATURES]
            for index in all_columns[np.ptp(X[train], axis=0) > 0]:
                evaluate("individual_omission", names[index], X[:, all_columns != index])
        randomized = rng.permutation(all_columns)
        for rate in (.1, .2, .4, .6, .8):
            retained = np.sort(randomized[int(rate*len(all_columns)):])
            evaluate("missing_retrain", str(rate), X[:, retained])
        ordering = rng.permutation(np.unique(groups[train]))
        for fraction in (.01, .05, .1, .25, .5, .75, 1.):
            included = ordering[:max(1, int(np.ceil(fraction*len(ordering))))]
            indexes = train[np.isin(groups[train], included)]
            evaluate("size_full", str(fraction), X, indexes)
            evaluate("size_length", str(fraction), lengths, indexes)
        learners = {
            "random_forest": RandomForestClassifier(n_estimators=100, random_state=seed,
                                                     class_weight="balanced", n_jobs=1),
            "extra_trees": ExtraTreesClassifier(n_estimators=100, random_state=seed,
                                               class_weight="balanced", n_jobs=1),
            "histogram_boosting": HistGradientBoostingClassifier(random_state=seed, class_weight="balanced"),
            "xgboost": XGBClassifier(n_estimators=100, max_depth=6, n_jobs=1,
                                      random_state=seed, tree_method="hist"),
            "lightgbm": LGBMClassifier(n_estimators=100, random_state=seed, n_jobs=1, verbosity=-1),
            "mlp": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,), random_state=seed,
                                                                 max_iter=100, early_stopping=True)),
        }
        for name, model in learners.items():
            evaluate("learner", name, X, model=model)
    write_csv(output, metrics)
    print(f"seed={seed} comparisons={len(metrics)}", flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=min(len(SEEDS), int(os.getenv("OMP_NUM_THREADS", "1")))) as pool:
        list(pool.map(designs, SEEDS))
    atomic_json(OUT / "controls/complete.json", {"seeds": SEEDS})
