"""Evaluate fixed historical fits on source-screened unseen CodeNet problems."""

import csv
import json

import numpy as np
import pyarrow.parquet as pq
from sklearn.preprocessing import StandardScaler

from behavior import vectors
from common import OUT, PLAN, index_and_folds, scores, write_table
from deltacode.codenet_cohort import CACHE
from deltacode.codenet_lexical import diff
from deltacode.extension_v1.cohort import CLASSES
from deltacode.extension_v1.design import matrices
from deltacode.pbs import atomic_json, file_digest
from inference import paired_bootstrap
from lexical import CACHE as LEXICAL_CACHE, vectorizer
from prediction import fit_path, join, train_distribution


def load_candidate(columns, key):
    by_shard={}
    for row in key:
        by_shard.setdefault(row["source_file"],set()).add(row["sample_id"])
    rows={}
    for shard, ids in by_shard.items():
        for row in pq.read_table(CACHE/shard, columns=["sample_id",*columns]).to_pylist():
            if row["sample_id"] in ids:
                rows[row["sample_id"]]=row
    if len(rows)!=len(key):
        raise ValueError("Candidate keys changed after screening")
    return [rows[row["sample_id"]] for row in key]


def run():
    manifest_path=OUT/"confirmatory_screen.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Run the source-only screening first")
    manifest=json.loads(manifest_path.read_text())
    if manifest["rows"]<2000 or manifest["components"]<25:
        atomic_json(OUT/"confirmation_gate.json",{"status":"insufficient_source_support","source_screen":manifest,
                    "candidate_verdicts_read":0})
        return
    with (OUT/"confirmatory_screen_keys.csv").open() as stream:
        keys=list(csv.DictReader(stream))
    source=load_candidate(["program_before","program_after","language_before"],keys)
    built=[vectors(row["program_before"],row["program_after"],row["language_before"]) for row in source]
    dependency=[]
    from deltacode.extension_v1.features import extract
    for row, design in zip(source,built):
        detail=extract(row["program_before"],row["program_after"],row["language_before"])
        dependency.append(design["relational"]+detail["dependency"])
    index,historical=matrices()
    _,y,before,after,_,_,train,val,_=index_and_folds(42,index)
    historical_edits=[]
    with LEXICAL_CACHE.open() as stream:
        for i,line in enumerate(stream):
            sample,_,edit,*_=json.loads(line)
            if sample!=index["sample_id"][i]:
                raise ValueError("Training lexical rows not aligned")
            historical_edits.append(edit)
    lexical=vectorizer(split_tokens=True).fit(historical_edits[i] for i in train)
    features=lexical.transform(historical_edits)
    candidate=lexical.transform([diff(x["program_before"],x["program_after"],True) for x in source])
    scaled_blocks={}
    for label,history,prospective in (
        ("original",historical["legacy_full"],[row["legacy"] for row in built]),
        ("relational",historical["legacy_relational"],[row["relational"] for row in built]),
        ("control",historical["legacy_dependency"],dependency),
    ):
        preprocessing=StandardScaler().fit(history[train])
        scaled_blocks[label]=(preprocessing.transform(history),preprocessing.transform(prospective))
    original, new_original=scaled_blocks["original"]
    scaled_blocks["lexical"]=(features,candidate)
    scaled_blocks["lexical_original"]=(join(features,original),join(candidate,new_original))
    code_and_metadata={}
    for name,(known,new) in scaled_blocks.items():
        model,selected,_,trials=fit_path(known,y,train,val)
        code_and_metadata[name]={"p":model.predict_proba(new).tolist(),"selected":selected,"trials":trials}
    prior_one_hot=np.eye(3)[before]
    old_rel,new_rel=scaled_blocks["relational"]
    model,selected,_,trials=fit_path(join(old_rel,prior_one_hot),after,train,val)
    _,probability,alpha,_=train_distribution(after,before,train,val,3,PLAN["smoothing_grid"])
    context_matrix={str(context):model.predict_proba(join(new_rel,np.tile(np.eye(3)[context],(len(source),1)))).tolist()
                    for context in range(3)}
    # Store predictions for each candidate under each possible prior verdict before reading target labels.
    submissions={"code":code_and_metadata,"known_role_counterfactuals":context_matrix,
                 "prior_probability":probability.tolist(),"prior_alpha":alpha,
                 "known_selected":selected,"known_trials":trials,
                 "sample_ids":[row["sample_id"] for row in keys]}
    raw=OUT/"confirmatory_blind_predictions.json"
    atomic_json(raw,submissions)
    labels=load_candidate(["label_value"],keys)
    y_test=np.array([CLASSES.index(row["label_value"]) for row in labels])
    label_support=np.bincount(y_test,minlength=9)
    prior,y_after=np.divmod(y_test,3)
    report={"source_screen":manifest,"prediction_sha256":file_digest(raw),
            "observed_class_support":label_support.tolist(),"support_threshold":20}
    if min(label_support)<20:
        atomic_json(OUT/"confirmation_gate.json",{**report,"status":"insufficient_label_support",
                    "note":"Predictions frozen before accessing outcomes. Class support gate prevents confirmatory claim."})
        return
    outcomes, pa = {}, {}
    for name,record in code_and_metadata.items():
        pa["code",name]=np.array(record["p"])
        outcomes[f"code_{name}"]=scores(y_test,pa["code",name].argmax(axis=1),pa["code",name],9)
    pa["known","prior"]=probability[prior]
    by_prior=np.array([context_matrix[str(i)] for i in range(3)])
    pa["known","relational"]=by_prior[prior,np.arange(len(prior))]
    for name in ("prior","relational"):
        p=pa["known",name]
        outcomes["known_"+name]=scores(y_after,p.argmax(axis=1),p,3)
    groups=[row["clone_component"] for row in keys]
    effects=[]
    for setting,name,baseline in (("code","relational","original"),("code","control","relational"),
                                  ("code","lexical_original","lexical"),("known","relational","prior")):
        a,b=pa[setting,name],pa[setting,baseline]
        actual=y_test if setting=="code" else y_after
        effects.append({"setting":setting,"arm":name,"baseline":baseline,**paired_bootstrap(
            groups,actual,a.argmax(axis=1),b.argmax(axis=1),a,b,a.shape[1],10000,8371)})
    write_table(OUT/"confirmation_effects.csv",effects)
    atomic_json(OUT/"confirmation_gate.json",{**report,"status":"source_screened_unused_problem_comparison",
                 "qualifier":"Possible shared authors, capped near-duplicate screen, and historical eligibility parsing.",
                 "metrics":outcomes})


if __name__=="__main__":
    run()
