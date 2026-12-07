"""Train-only sparse lexical designs and validation-selected hybrid controls."""

import gc
from itertools import chain
import json
import os
import re

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from common import DATASET, PLAN, ROOT, finished
from prediction import join, predict_arm, scaled
from deltacode.codenet_lexical import terms
from deltacode.extension_v1.cohort import HISTORICAL
from deltacode.extension_v1.design import matrices
from deltacode.pbs import atomic_json, file_digest

CACHE = HISTORICAL / "lexical/documents.jsonl"
ENDPOINT_TOKEN = re.compile(r"[A-Za-z_]\w*\Z")
KEYWORDS = frozenset("""if else elif for while do switch case default break continue return goto try
except catch finally throw throws raise assert def class extends super this new delete import from
public private protected static final synchronized volatile const auto void bool boolean byte
short int long float double char unsigned signed struct union enum typedef namespace using nullptr
null None True False true false and or not in is lambda yield with pass print scanf sizeof""".split())


def token_documents(index):
    signed, chars, before, after = [], [], [], []
    with CACHE.open() as stream:
        for i, line in enumerate(stream):
            sample, label, diff, change, old, new = json.loads(line)
            if sample != index["sample_id"][i] or label != index["label_value"][i]:
                raise ValueError("Lexical document cache membership or label mismatch")
            signed.append(diff)
            chars.append(change)
            before.append(old)
            after.append(new)
    if len(signed) != len(index["sample_id"]):
        raise ValueError("Truncated lexical document cache")
    return signed, chars, before, after


def vectorizer(characters=False, split_tokens=False):
    config = PLAN["lexical"]
    if characters:
        options = {"analyzer": "char", "ngram_range": tuple(config["character_ngrams"])}
    else:
        options = {"tokenizer": str.split if split_tokens else terms, "token_pattern": None,
                   "ngram_range": tuple(config["token_ngrams"])}
    return TfidfVectorizer(**options, lowercase=False, min_df=config["min_df"],
                           max_features=config["max_features"], dtype=np.float64)


def normalized_edits(documents):
    for document in documents:
        normalized = []
        for item in document.split():
            side, _, token = item.partition("_")
            if ENDPOINT_TOKEN.fullmatch(token) and token not in KEYWORDS:
                token = "<identifier>"
            normalized.append(f"{side}_{token}")
        yield " ".join(normalized)


def make_designs(documents, train):
    signed, chars, before, after = documents
    endpoint = vectorizer().fit(chain((before[i] for i in train), (after[i] for i in train)))
    old = endpoint.transform(before)
    new = endpoint.transform(after)
    yield "before_tfidf", old
    yield "after_tfidf", new
    yield "concat_tfidf", join(old, new)
    delta = (new - old).tocsr()
    yield "signed_tfidf_difference", delta
    yield "absolute_tfidf_difference", abs(delta)
    del delta, old, new
    gc.collect()

    for name, documents, char in (
        ("edited_tfidf", signed, False),
        ("normalized_edited_tfidf", list(normalized_edits(signed)), False),
        ("character_tfidf", chars, True),
    ):
        yield name, vectorizer(characters=char, split_tokens=True).fit(
            documents[i] for i in train).transform(documents)
    old = [" ".join(t.removeprefix("removed_") for t in doc.split() if t.startswith("removed_")) for doc in signed]
    new = [" ".join(t.removeprefix("inserted_") for t in doc.split() if t.startswith("inserted_")) for doc in signed]
    edited = vectorizer(split_tokens=True).fit(chain((old[i] for i in train), (new[i] for i in train)))
    deletions, insertions = edited.transform(old), edited.transform(new)
    yield "removed_tfidf", deletions
    yield "inserted_tfidf", insertions
    yield "two_channel_edit_tfidf", join(deletions, insertions)


def run_lexical(folder, data):
    index, _, _, _, _, _, train, _, _ = data
    documents = token_documents(index)
    scores = {}
    best, best_matrix = None, None
    for name, matrix in make_designs(documents, train):
        predict_arm(folder, data, "code", name, matrix, prepared=True)
        record = json.loads((folder / f"code-{name}.json").read_text())
        score = record["selected"]["validation_macro_f1"]
        scores[name] = score
        if best is None or score > scores[best]:
            best, best_matrix = name, matrix
        print(f"lexical selection seed={folder.name} arm={name} validation={score}", flush=True)
    del documents
    gc.collect()
    atomic_json(folder / "lexical_choice.json", {
        "choice": best, "validation_macro_f1": scores, "cache_sha256": file_digest(CACHE),
        "pbs_job": os.getenv("PBS_JOBID"),
    })
    cache_path = folder / "selected_lexical.npz"
    temporary = cache_path.with_name("selected_lexical.partial.npz")
    sparse.save_npz(temporary, best_matrix)
    temporary.replace(cache_path)
    atomic_json(folder / "lexical_input.json", {"sha256": file_digest(cache_path), "arm": best})
    fit_hybrids(folder, data, best_matrix)


def fit_hybrids(folder, data, best_matrix):
    index, _, _, _, _, _, train, _, _ = data
    static_index, designs = matrices()
    if static_index["sample_id"] != index["sample_id"]:
        raise ValueError("Static and lexical rows disagree")
    length = pq.read_table(DATASET, columns=["lengths"])["lengths"].combine_chunks().values.to_numpy()
    length = scaled(length.reshape(-1, 3), train)
    original = scaled(designs["legacy_full"], train)
    roles = scaled(designs["legacy_relational"][:, 180:], train)
    l5 = scaled(designs["l5"], train)
    del designs
    for setting in ("code", "known"):
        predict_arm(folder, data, setting, "lexical_selected", best_matrix, prepared=True)
        for arm, block in (("lexical_original", original), ("lexical_relational", roles),
                           ("lexical_l5", l5), ("lexical_length", length)):
            if not finished(folder, setting, arm):
                predict_arm(folder, data, setting, arm, join(best_matrix, block), prepared=True)
        if not finished(folder, setting, "lexical_noise"):
            noise = np.random.default_rng(PLAN["noise_seed"]).standard_normal(original.shape, dtype=np.float32)
            predict_arm(folder, data, setting, "lexical_noise", join(best_matrix, scaled(noise, train)),
                        prepared=True)


if __name__ == "__main__":
    import argparse
    from common import OUT, index_and_folds
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    run_lexical(OUT / "prediction" / str(args.seed), index_and_folds(args.seed))
