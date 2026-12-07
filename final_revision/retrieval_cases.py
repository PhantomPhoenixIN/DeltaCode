"""Recover representative successes and failures from fixed hard retrieval pools."""

import csv
import json

import numpy as np

from common import OUT
from deltacode.codenet_lexical import diff
from deltacode.pbs import atomic_json
from deltacode.representation import LANGUAGES
from itertools import permutations
from retrieval import method_similarities, metrics


def select(rows, predicate, limit=5):
    families=set()
    picks=[]
    for row in rows:
        if predicate(row) and row["family"] not in families:
            picks.append(row)
            families.add(row["family"])
        if len(picks)==limit:break
    return picks


def run():
    dataset=json.loads((OUT/"behavior_fixtures.json").read_text())["rows"]
    with (OUT/"retrieval_queries.csv").open() as stream:
        eligible=[r for r in csv.DictReader(stream) if r["method"]=="relational" and r["size"]=="100"
                  and r["requested_hard_fraction"]=="0.5"]
    rng=np.random.default_rng(25501)
    order=rng.permutation(len(eligible))
    shuffled=[eligible[i] for i in order]
    selections={"success":select(shuffled,lambda r:float(r["recall_1"])==1 and int(r["signed_collision_negatives"])>4),
                "failure":select(shuffled,lambda r:float(r["recall_5"])==0)}
    wanted={(r["source"],r["target"],r["template"]):(category,r) for category,rows in selections.items() for r in rows}
    corpus={language:sorted((r for r in dataset if r["language"]==language),key=lambda r:r["template"])
            for language in LANGUAGES}
    replay=np.random.default_rng(240631)
    cases=[]
    for src,dst in permutations(LANGUAGES,2):
        a,b=corpus[src],corpus[dst]
        n=len(a)
        if any(key[:2]==(src,dst) for key in wanted):
            documents=lambda rows:[diff(r["before"],r["after"],True) for r in rows]
            similarities,_=method_similarities(a,b,documents(a),documents(b))
            signed=np.asarray([row["features"]["signed"] for row in b])
        for query in range(n):
            others=np.flatnonzero(np.arange(n)!=query)
            random=replay.permutation(others)
            identity=(src,dst,a[query]["template"])
            if identity not in wanted:continue
            category,record=wanted[identity]
            exact=(signed==a[query]["features"]["signed"]).all(axis=1)
            same_family=np.array([row["family"]==a[query]["family"] for row in b])
            hard_order=others[np.lexsort((others,-similarities["edit_tfidf"][query,others],
                                        -same_family[others].astype(int),-exact[others].astype(int)))]
            hard=hard_order[:50]
            rest=random[~np.isin(random,hard)][:49]
            pool=np.r_[query,hard,rest]
            local=similarities["relational"][query,pool]
            r=metrics(local,0)
            if abs(r["mrr"]-float(record["mrr"]))>1e-12:
                raise ValueError("Failed to reproduce published query ranking")
            winner=pool[1+int(local[1:].argmax())]
            cases.append({"category":category,"query":a[query],"relevant_counterpart":b[query],
                          "top_distractor":b[winner],"expected_rr":float(r["mrr"]),
                          "distractor_similarity":float(local[1:].max()),"relevant_similarity":float(local[0]),
                          "signed_collision_negatives":int(record["signed_collision_negatives"])})
    atomic_json(OUT/"qualitative_retrieval_cases.json",{"cases":cases,"seed":25501,"pool_size":100,
                "relevance":"same authored transformation family and context, rendered in target language"})


if __name__=="__main__":
    run()
