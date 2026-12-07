"""Evaluate fixed-instance edit retrieval at multiple candidate difficulties."""

from collections import defaultdict
from itertools import permutations
import json
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from common import OUT, write_table
from deltacode.codenet_lexical import diff
from deltacode.representation import LANGUAGES


def metrics(scores, target):
    chosen = scores[target]
    low = int(np.count_nonzero(scores > chosen + 1e-12)) + 1
    high = int(np.count_nonzero(scores >= chosen - 1e-12))
    ranks = np.arange(low, high + 1)
    return {"mrr": np.mean(1/ranks), "recall_1": np.mean(ranks<=1), "recall_5": np.mean(ranks<=5),
            "recall_10": np.mean(ranks<=10), "ndcg_10":np.mean((ranks<=10) / np.log2(ranks+1)),
            "expected_rank":float(ranks.mean()), "tied": int(high>low)}


def method_similarities(query, target, edited_q, edited_t):
    output = {}
    costs = {}
    methods = ("length", "signed", "raw_ast", "legacy", "relational", "l0", "l1", "l2", "l3", "l4", "l5")
    for method in methods:
        start = perf_counter()
        a,b = (np.array([row["features"][method] for row in rows], dtype=np.float32) for rows in (query,target))
        output[method] = cosine_similarity(a,b)
        costs[method] = (perf_counter()-start, b.nbytes)
    for method, params in (("edit_tfidf", {"tokenizer":str.split, "token_pattern":None, "ngram_range":(1,2)}),
                           ("character", {"analyzer":"char", "ngram_range":(3,4)})):
        start = perf_counter()
        vectorizer = TfidfVectorizer(lowercase=False, max_features=12000, dtype=np.float32, **params).fit(edited_t)
        a,b = vectorizer.transform(edited_q),vectorizer.transform(edited_t)
        output[method] = cosine_similarity(a,b)
        costs[method] = (perf_counter()-start, b.data.nbytes+b.indptr.nbytes+b.indices.nbytes)
    start = perf_counter()
    a,b = [set(text.split()) for text in edited_q], [set(text.split()) for text in edited_t]
    output["jaccard"] = np.array([[len(x&y)/len(x|y) if x|y else 0 for y in b] for x in a])
    costs["jaccard"] = perf_counter()-start, None
    output["hybrid"] = (output["edit_tfidf"]+output["relational"])/2
    output["random"] = np.zeros_like(output["signed"])
    return output,costs


def run():
    content = json.loads((OUT / "behavior_fixtures.json").read_text())
    rng = np.random.default_rng(240631)
    corpus = {language:sorted((row for row in content["rows"] if row["language"]==language),
                              key=lambda row:row["template"]) for language in LANGUAGES}
    documents = {lang:[diff(row["before"],row["after"], True) for row in rows] for lang, rows in corpus.items()}
    if len({tuple(row["template"] for row in rows) for rows in corpus.values()}) != 1:
        raise ValueError("Lost cross-language correspondence")
    n = len(corpus[LANGUAGES[0]])
    detailed,cost_rows = [],[]
    for src,dst in permutations(LANGUAGES,2):
        a,b = corpus[src],corpus[dst]
        sims,cost = method_similarities(a,b,documents[src],documents[dst])
        for method,(seconds,storage) in cost.items():
            cost_rows.append({"source":src,"target":dst,"method":method,"full_pairwise_runtime_seconds":seconds,
                              "target_numeric_index_bytes":storage,"queries":n,"index_size":n})
        signed = np.asarray([row["features"]["signed"] for row in b])
        positions = np.arange(n)
        for query in range(n):
            others = positions[positions!=query]
            random = rng.permutation(others)
            exact = np.equal(signed, a[query]["features"]["signed"]).all(axis=1)
            same_family = np.array([row["family"] == a[query]["family"] for row in b])
            hard_order = others[np.lexsort((others,-sims["edit_tfidf"][query,others],
                                            -same_family[others].astype(int),-exact[others].astype(int)))]
            for size in (24,100,250,n):
                for fraction in (0,.5):
                    hard_n = int(round((size-1)*fraction))
                    hard = hard_order[:hard_n]
                    rest = random[~np.isin(random,hard)][:size-1-hard_n]
                    pool = np.concatenate(([query],hard,rest))
                    relevant = 0
                    for method, matrix in sims.items():
                        detailed.append({"source":src,"target":dst,"size":size,"requested_hard_fraction":fraction,
                           "signed_collision_negatives":int(exact[pool[1:]].sum()),
                           "same_family_negatives":int(same_family[pool[1:]].sum()),"method":method,
                           "template":a[query]["template"],"family":a[query]["family"],
                           **metrics(matrix[query,pool],relevant)})
    write_table(OUT / "retrieval_queries.csv", detailed)
    write_table(OUT / "retrieval_cost.csv", cost_rows)
    grouped = defaultdict(list)
    for row in detailed:
        grouped[tuple(row[k] for k in ("source","target","size","requested_hard_fraction","method"))].append(row)
    summary = []
    for keys,rows in sorted(grouped.items()):
        summary.append({**dict(zip(("source","target","size","requested_hard_fraction","method"),keys)),
                        **{f"mean_{k}":float(np.mean([row[k] for row in rows]))
                           for k in ("mrr","recall_1","recall_5","recall_10","ndcg_10","tied",
                                     "signed_collision_negatives","same_family_negatives")},
                        "median_expected_rank":float(np.median([row["expected_rank"] for row in rows]))})
    write_table(OUT / "retrieval_summary.csv", summary)


if __name__ == "__main__":
    run()
