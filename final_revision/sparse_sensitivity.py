"""Matched class-weighted sparse logistic-loss sensitivity with predeclared controls."""

import argparse
import json
import os
import time

import numpy as np
import pyarrow.parquet as pq
from scipy.special import log_expit, softmax
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight

from common import DATASET, OUT, PLAN, f1_from_confusion, index_and_folds, finished, save_predictions
from deltacode.extension_v1.design import matrices
from lexical import CACHE, vectorizer
from prediction import join, scaled

ALPHAS = (1e-5, 1e-4, 1e-3)
BUDGET = 25


def selected(matrix, truth, train, validation, seed):
    results=[]
    weights=compute_sample_weight("balanced",truth[train])
    train_data=matrix[train]
    for alpha in ALPHAS:
        start=time.monotonic()
        model=SGDClassifier(loss="log_loss",alpha=alpha,max_iter=BUDGET,tol=None,
                            random_state=seed,average=True,shuffle=True,n_jobs=1)
        model.fit(train_data,truth[train],sample_weight=weights)
        score = float(f1_from_confusion(confusion_matrix(truth[validation],model.predict(matrix[validation]),
                                                        labels=np.arange(len(model.classes_)))))
        results.append((model,{"alpha":alpha,"epochs":int(model.n_iter_),"validation_macro_f1":score,
                               "wall_seconds":time.monotonic()-start}))
    model,info=max(results,key=lambda entry:entry[1]["validation_macro_f1"])
    return model,info,[row for _,row in results]


def run(seed):
    index, features=matrices()
    data=index_and_folds(seed,index)
    _,y,before,after,_,_,train,validation,test=data
    documents=[]
    with CACHE.open() as stream:
        for i,line in enumerate(stream):
            sample,verdict,edit,*_=json.loads(line)
            if sample!=index["sample_id"][i] or verdict!=index["label_value"][i]:
                raise ValueError("Edited-document cache is misaligned")
            documents.append(edit)
    print(f"{seed}: cache aligned, fitting edited-token vocabulary",flush=True)
    lexical=vectorizer(split_tokens=True).fit(documents[i] for i in train).transform(documents)
    del documents
    original=scaled(features["legacy_full"],train)
    roles=scaled(features["legacy_relational"][:,180:],train)
    l5=scaled(features["l5"],train)
    del features
    lengths=pq.read_table(DATASET,columns=["lengths"])["lengths"].combine_chunks().values.to_numpy().reshape(-1,3)
    noise=np.random.default_rng(PLAN["noise_seed"]).standard_normal(original.shape,dtype=np.float32)
    arms = {
        "original": (original,), "relational": (original, roles), "l5": (l5,),
        "lexical": (lexical,), "lexical_original": (lexical,original), "lexical_roles": (lexical,roles),
        "lexical_l5": (lexical,l5), "lexical_length":(lexical,scaled(lengths,train)),
        "lexical_noise":(lexical,scaled(noise,train)),
    }
    folder=OUT/"sparse_sensitivity"/str(seed)
    prior=np.eye(3)[before]
    for setting in ("code","known"):
        truth=y if setting=="code" else after
        for name,blocks in arms.items():
            if finished(folder,setting,name):
                continue
            if setting=="known" and name not in ("lexical","lexical_original","lexical_l5"):
                continue
            inputs=blocks if setting=="code" else (*blocks,prior)
            matrix=join(*inputs) if len(inputs)>1 else inputs[0]
            start=time.monotonic()
            model, info, trials=selected(matrix,truth,train,validation,seed)
            logits=model.decision_function(matrix[test])
            probability=softmax(log_expit(logits),axis=1) if logits.ndim==2 else model.predict_proba(matrix[test])
            save_predictions(folder,setting,name,test,index,before,y,truth,probability.argmax(axis=1),
                         probability,{"selected":info,"trials":trials,"seconds":time.monotonic()-start,
                         "pbs_job":os.getenv("PBS_JOBID"),"optimizer":"fixed-epoch averaged one-vs-rest logistic loss"})
            del matrix


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("seed",type=int,choices=PLAN["seeds"])
    args=parser.parse_args()
    run(args.seed)
