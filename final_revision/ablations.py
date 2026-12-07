"""Disjoint feature-family ablations of the cumulative 341-coordinate input."""

import argparse
import json
import os
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
import warnings

from common import OUT, PLAN, index_and_folds, save_predictions, finished
from deltacode.extension_v1.design import matrices
from prediction import scaled

FAMILIES = {
    "edit_magnitude": list(range(7)),
    "lexical_other": list(range(7,14)),
    "raw_ast": list(range(18,82)),
    "normalized_structure": list(range(14,18)) + list(range(82,127)),
    "signed": list(range(127,172)),
    "relative": list(range(172,217)),
    "localized": list(range(217,316)),
    "operand_order": [316,317],
    "operator_change": [318,328,332],
    "literals_thresholds": [319,320],
    "call_and_argument": [321,322,323],
    "index_roles": [324],
    "assignment_roles": [325,326],
    "other_relational_roles": [327,329,330,331,333,334,335],
    "availability": [336],
    "argument_provenance": [337,338],
    "control_ancestry": [339,340],
}
assert sorted(i for columns in FAMILIES.values() for i in columns)==list(range(341))


def run(family, seed, learner):
    index, static=matrices()
    data=index_and_folds(seed,index)
    _, y, before, _, _, _, train, validation, test=data
    l5=scaled(static["l5"],train)
    if l5.shape[1]!=341 or not np.array_equal(static["l5"][:,316:336],static["legacy_relational"][:,180:]):
        raise ValueError("Unexpected feature schema")
    original=scaled(static["legacy_full"],train)
    dropped=np.asarray(FAMILIES[family])
    kept=np.setdiff1d(np.arange(l5.shape[1]),dropped)
    noise=np.random.default_rng(PLAN["noise_seed"]).standard_normal((len(y),len(dropped)),dtype=np.float32)
    designs={"without":l5[:,kept],"alone":l5[:,dropped],
             "original_plus":np.column_stack((original,l5[:,dropped])),
             "noise_replacement":np.column_stack((l5[:,kept],noise))}
    if family=="edit_magnitude":
        designs.update({"full":l5,"original":original})
    folder=OUT/"ablations"/learner/family/str(seed)
    for name, matrix in designs.items():
        if finished(folder,"code",name):
            continue
        started=time.monotonic()
        if learner=="histogram":
            model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,early_stopping=False,
                                                 random_state=seed)
        else:
            model=LogisticRegression(C=.1,max_iter=3000,tol=1e-4)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always",ConvergenceWarning)
            model.fit(matrix[train],y[train])
        prob=model.predict_proba(matrix[test])
        save_predictions(folder,"code",name,test,index,before,y,y,prob.argmax(axis=1),prob,
                         {"feature_family":family,"coordinates":dropped.tolist(),"learner":learner,
                          "validation_accuracy": float(np.mean(model.predict(matrix[validation])==y[validation])),
                          "convergence_warnings":[str(warning.message) for warning in caught],
                          "seconds":time.monotonic()-started,"pbs_job":os.getenv("PBS_JOBID")})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("family",choices=FAMILIES)
    parser.add_argument("learner",choices=("logistic","histogram"))
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    run(args.family,args.seed,args.learner)
