"""Repository and generator holdouts on the preserved 416-candidate resolution pool."""

from collections import defaultdict
import json
from itertools import product

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from common import OUT, write_table
from deltacode.apr_sources import apply
from deltacode.codenet_lexical import diff, terms
from deltacode.extension_v1.features import extract
from deltacode.pbs import atomic_json
from deltacode.quixbugs import sha
from deltacode.swe_lomo import CACHE, collect, group_candidates, parse_patch


def candidate_data():
    original, augmented = [], {}
    for family, task, repo, revision, patch, label in collect():
        cached = CACHE / (sha(family + task + sha(patch) + revision) + ".json")
        if not cached.is_file():
            continue
        record = json.loads(cached.read_text())
        if "vector" not in record:
            continue
        original.append(record)
        before, after, edits, static = [], [], [], []
        for path, hunks in sorted(parse_patch(patch).items()):
            previous = (CACHE/(sha("|".join((repo,revision,path)))+".source")).read_text()
            current = apply(previous, hunks)
            before.append(previous)
            after.append(current)
            edits.append(diff(previous,current,True))
            evidence=extract(previous,current,"python")
            if not evidence["available"]:
                raise ValueError(f"Extended extraction failed on previously eligible: {task}")
            static.append(evidence)
        if [sha(x) for x in before]!=record["before_hashes"] or [sha(x) for x in after]!=record["after_hashes"]:
            raise ValueError("Reconstruction changed inputs")
        sums={block: np.sum([d[block] for d in static],axis=0)
              for block in ("l0","raw_ast","structure","context","relational","dependency")}
        vector=np.asarray(record["vector"])
        legacy=vector
        l5=np.concatenate((sums["l0"],sums["structure"],np.abs(sums["raw_ast"]),
                           np.abs(vector[:45]),vector,sums["context"],sums["relational"],sums["dependency"]))
        augmented[family,task]={"before":"\n".join(before),"after":"\n".join(after),
                                "edit":"\n".join(edits),"relational":np.r_[vector,sums["relational"]],
                                "l5_file_aggregation":l5}
    unique, groups = group_candidates(original)
    return unique,groups,[augmented[row["family"],row["task"]] for row in unique]


def evaluate():
    unique,groups,extras=candidate_data()
    assert len(unique)==416
    repo=np.array([row["repo"] for row in unique])
    family=np.array([row["family"] for row in unique])
    y=np.array([row["label"] for row in unique])
    design={"length":np.array([row["size"] for row in unique]),
            "original":np.array([row["vector"] for row in unique]),
            "relational":np.array([row["relational"] for row in extras]),
            "l5_file_aggregation":np.array([row["l5_file_aggregation"] for row in extras])}
    comparisons=[]
    for name in sorted(set(repo)):
        comparisons.append(("repository",name,repo!=name,repo==name))
    for name in sorted(set(family)):
        comparisons.append(("generator",name,family!=name,family==name))
    for a,b in product(sorted(set(repo)),sorted(set(family))):
        comparisons.append(("joint",f"{a}/{b}",(repo!=a)&(family!=b),(repo==a)&(family==b)))
    output, predictions, support=[],[],[]
    for protocol, label, training, testing in comparisons:
        test=np.flatnonzero(testing)
        train=np.flatnonzero(training & ~np.isin(groups,groups[test]))
        valid=min(len(train),len(test))>=10 and len(set(y[train]))==len(set(y[test]))==2
        support.append({"protocol":protocol,"fold":label,"train":len(train),"test":len(test),
                        "test_issues":len({unique[i]["task"] for i in test}),"resolved":int(y[test].sum()),"valid":valid})
        if not valid: continue
        transformed={name:StandardScaler().fit(x[train]).transform(x) for name,x in design.items()}
        for key in ("before","after","edit"):
            documents=[row[key] for row in extras]
            model=TfidfVectorizer(tokenizer=str.split if key=="edit" else terms,
                                  token_pattern=None,ngram_range=(1,2),lowercase=False,max_features=12000,min_df=2)
            transformed[key+"_lexical"]=model.fit([documents[i] for i in train]).transform(documents)
        transformed["length_plus_original"]=np.column_stack((transformed["length"],transformed["original"]))
        transformed["lexical_plus_original"]=sparse.hstack((transformed["edit_lexical"],transformed["original"])).tocsr()
        fold_results=[]
        for arm,X in transformed.items():
            clf=LogisticRegression(C=1,max_iter=3000,tol=1e-4).fit(X[train],y[train])
            p=clf.predict_proba(X[test])[:,1]
            k=min(5,len(test))
            ap=average_precision_score(y[test],p)
            fold_results.append(dict(protocol=protocol,fold=label,arm=arm,train=len(train),test=len(test),
                         issues=len({unique[i]["task"] for i in test}),group_count=len(set(groups[test])),
                         prevalence=float(y[test].mean()),ap=ap,gain_over_prevalence=ap-y[test].mean(),
                         auc=roc_auc_score(y[test],p),brier=brier_score_loss(y[test],p),precision_top5=y[test[np.argsort(-p)[:k]]].mean()))
            predictions.extend({"protocol":protocol,"fold":label,"arm":arm,"issue":unique[i]["task"],
                                "generator":unique[i]["family"],"group":groups[i],"label":int(y[i]),
                                "probability":float(score)} for i,score in zip(test,p))
        reference=next(row["ap"] for row in fold_results if row["arm"]=="length")
        output.extend({**row,"gain_over_length":row["ap"]-reference} for row in fold_results)
    write_table(OUT/"swe_folds.csv",support)
    write_table(OUT/"swe_metrics.csv",output)
    write_table(OUT/"swe_predictions.csv",predictions)
    atomic_json(OUT/"swe_manifest.json",{"candidates":len(unique),"issues":len({row["task"] for row in unique}),
                 "scope":"Published test-suite resolution, task/endpoint groups purged across splits; no candidate execution.",
                 "features":"Historical original is the existing signed+localized multi-file vector. L5 is the listed file-aggregate variant."})


if __name__=="__main__":
    evaluate()
