"""Explore two-feature-family differences in differences under one learner."""

import argparse
import time

import numpy as np
from sklearn.linear_model import LogisticRegression

from ablations import FAMILIES
from common import OUT, PLAN, f1_from_confusion, index_and_folds, write_table
from deltacode.extension_v1.design import matrices
from prediction import scaled

CONTRASTS={
  "lexical_by_relational": ("edit_magnitude lexical_other","operand_order operator_change literals_thresholds call_and_argument index_roles assignment_roles other_relational_roles"),
  "structure_by_relational": ("normalized_structure raw_ast","operand_order operator_change literals_thresholds call_and_argument index_roles assignment_roles other_relational_roles"),
  "signed_by_localized": ("signed","localized"),
  "operand_by_operator": ("operand_order","operator_change"),
  "control_by_assignment": ("control_ancestry","assignment_roles"),
}


def run(name, seed):
    index, designs=matrices()
    _,y,_,_,_,_,train,val,test=index_and_folds(seed,index)
    matrix=scaled(designs["l5"],train)
    one,two=(np.array([column for family in side.split() for column in FAMILIES[family]]) for side in CONTRASTS[name])
    all_coords=np.arange(matrix.shape[1])
    _,groups=np.unique([index["split_group_id"][i] for i in test],return_inverse=True)
    n=int(groups.max())+1
    conf=[]
    train_diagnostics=[]
    for drop in ([],one,two,np.r_[one,two]):
        active=np.setdiff1d(all_coords,drop)
        start=time.monotonic()
        fit=LogisticRegression(C=.1,max_iter=3000,tol=1e-4).fit(matrix[train][:,active],y[train])
        guess=fit.predict(matrix[test][:,active])
        conf.append(np.bincount(groups*81+y[test]*9+guess,minlength=n*81).reshape(n,81))
        train_diagnostics.append((int(fit.n_iter_.max()),time.monotonic()-start))
    weights=np.random.default_rng(PLAN["bootstrap"]["seed"]+seed).multinomial(n,np.repeat(1/n,n),size=10000).astype(float)
    effects=[f1_from_confusion((weights@c).reshape(-1,9,9)) for c in conf]
    observed=[float(f1_from_confusion(c.sum(axis=0).reshape(9,9))) for c in conf]
    signs=np.array([1,-1,-1,1])
    bootstrap=signs@np.array(effects)
    outcome={"contrast":name,"seed":seed,"without_first_macro_f1":observed[1],
             "without_second_macro_f1":observed[2],"without_both_macro_f1":observed[3],
             "full_macro_f1":observed[0],"interaction_macro_f1":float(signs@observed),
             "lower_95":float(np.quantile(bootstrap,.025)),"upper_95":float(np.quantile(bootstrap,.975)),
             "iterations":str([value for value,seconds in train_diagnostics]),
             "fit_seconds":sum(seconds for value,seconds in train_diagnostics)}
    write_table(OUT/"interactions"/f"{name}-{seed}.csv",[outcome])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("contrast",choices=CONTRASTS)
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    run(args.contrast,args.seed)
