"""Full-cohort edited-text and one-sided lexical probes."""
import json
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
import re

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .codenet import SEEDS
from .codenet_cohort import OUT
from .codenet_confirm import CLASSES, metric
from .pbs import atomic_json
from .quixbugs import write_csv

TOKEN = re.compile(r"\w+|[^\w\s]")


def terms(text):
    return TOKEN.findall(text)


def diff(old, new, signed):
    left, right = old.splitlines(), new.splitlines()
    parts = []
    for op, a, b, c, d in SequenceMatcher(None, left, right, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        for side, lines in (("removed_", left[a:b]), ("inserted_", right[c:d])):
            if signed:
                parts.extend(side + token for token in terms("\n".join(lines)))
            else:
                parts.extend(lines)
    return " ".join(parts)


def work(seed, paths):
    results = []
    with (paths / "documents.jsonl").open() as stream:
        docs = [json.loads(line) for line in stream]
    assignment = pq.read_table(OUT / str(seed) / "splits.parquet")
    if assignment["sample_id"].to_pylist() != [d[0] for d in docs]:
        raise ValueError("Cached documents disagree with split order")
    partition = assignment["partition"].to_numpy()
    train, test = (np.flatnonzero(partition == i) for i in (0, 2))
    y = np.array([CLASSES.index(doc[1]) for doc in docs])
    for column, method in enumerate(("signed_tfidf", "char_tfidf", "before_only", "after_only"), start=2):
        if method == "char_tfidf":
            vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3,
                                         max_features=75_000, dtype=np.float32)
        else:
            tokenizer = str.split if method == "signed_tfidf" else terms
            vectorizer = TfidfVectorizer(tokenizer=tokenizer, token_pattern=None, lowercase=False,
                                         ngram_range=(1, 2), min_df=3, max_features=75_000, dtype=np.float32)
        model = make_pipeline(vectorizer, LogisticRegression(C=1, solver="liblinear",
                                                               class_weight="balanced", max_iter=150,
                                                               random_state=seed))
        model.fit([docs[i][column] for i in train], y[train])
        guessed = model.predict([docs[i][column] for i in test])
        rows = [dict(seed=seed, method=method, sample_id=docs[i][0], actual=y[i], predicted=value)
                for i, value in zip(test, guessed)]
        write_csv(paths / f"{seed}_{method}.csv", rows)
        results.append(dict(seed=seed, method=method, macro_f1=metric(y[test], guessed),
                            train=len(train), test=len(test)))
        print(f"seed={seed} method={method} macro-F1={results[-1]['macro_f1']:.5f}", flush=True)
    write_csv(paths / f"{seed}_metrics.csv", results)


def run():
    root = OUT / "lexical"
    root.mkdir(exist_ok=True)
    cache = root / "documents.jsonl"
    if not cache.exists():
        table = pq.ParquetFile(OUT / "cohort.parquet")
        temp = cache.with_suffix(".partial")
        with temp.open("w") as stream:
            for batch in table.iter_batches(columns=["sample_id", "label_value", "program_before", "program_after"]):
                for row in batch.to_pylist():
                    old, new = row["program_before"], row["program_after"]
                    stream.write(json.dumps([row["sample_id"], row["label_value"], diff(old, new, True),
                                             diff(old, new, False), old, new]) + "\n")
        temp.replace(cache)
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(work, seed, root) for seed in SEEDS if not (root / f"{seed}_metrics.csv").exists()]
        for future in futures:
            future.result()
    atomic_json(root / "complete.json", {"seeds": SEEDS})


if __name__ == "__main__":
    run()
