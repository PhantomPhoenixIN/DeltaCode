"""Paired family-level uncertainty for the expanded controlled tasks."""

from collections import defaultdict
import csv
import json

import numpy as np

from common import OUT, PLAN, write_table


def records(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def auc_boot(truth, family, probabilities, draws):
    positive,negative=np.flatnonzero(truth==1),np.flatnonzero(truth==0)
    positive_group,negative_group=family[positive],family[negative]
    n=draws.shape[1]
    a=probabilities[positive,None]
    b=probabilities[negative][None,:]
    concordance=(a>b).astype(float)+.5*(a==b)
    keys=positive_group[:,None]*n+negative_group[None,:]
    numerator_matrix=np.bincount(keys.ravel(),weights=concordance.ravel(),minlength=n*n).reshape(n,n)
    num=np.einsum("bi,ij,bj->b",draws,numerator_matrix,draws,optimize=True)
    denom=(draws@np.bincount(positive_group,minlength=n))*(draws@np.bincount(negative_group,minlength=n))
    return np.divide(num,denom,out=np.full(len(draws),np.nan),where=denom>0)


def behavior():
    directory=OUT/"behavior_predictions.csv"
    arms=defaultdict(dict)
    labels={}
    for row in records(directory):
        if row["split"]!="family_disjoint":
            continue
        key=row["template"]
        arms[row["arm"]][key]=float(row["probability"])
        labels[key]=(int(row["label"]),row["family"])
    keys=sorted(labels)
    actual=np.asarray([labels[k][0] for k in keys])
    _,categories=np.unique([labels[k][1] for k in keys],return_inverse=True)
    n=int(categories.max())+1
    rng=np.random.default_rng(PLAN["bootstrap"]["seed"])
    draws=rng.multinomial(n,np.full(n,1/n),size=10000)
    rows=[]
    reference=None
    for arm in ("legacy","relational","l0","l5","raw_ast","length"):
        p=np.array([arms[arm][key] for key in keys])
        estimate=auc_boot(actual,categories,p,np.ones((1,n)))[0]
        values=auc_boot(actual,categories,p,draws)
        if reference is None:
            reference=values
            ref_point=estimate
        delta=values-reference
        rows.append({"arm":arm,"auc":estimate,"auc_lower":float(np.nanquantile(values,.025)),
                     "auc_upper":float(np.nanquantile(values,.975)),"delta_vs_legacy":estimate-ref_point,
                     "delta_lower":float(np.nanquantile(delta,.025)),"delta_upper":float(np.nanquantile(delta,.975)),
                     "eligible_draws":int(np.isfinite(values).sum()),"families":n})
    write_table(OUT/"behavior_auc_intervals.csv",rows)


def retrieval():
    path=OUT/"retrieval_queries.csv"
    scores=defaultdict(dict)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if row["method"] not in ("legacy","relational","l5","edit_tfidf","hybrid"):
                continue
            condition=(row["size"],row["requested_hard_fraction"])
            key=(row["template"],row["source"],row["target"])
            scores[condition][row["method"],key]=float(row["mrr"])
    output=[]
    for (size,fraction),results in sorted(scores.items(),key=lambda item:(int(item[0][0]),float(item[0][1]))):
        keys=sorted(key for arm,key in results if arm=="legacy")
        _,groups=np.unique([key[0].split("/")[0] for key in keys],return_inverse=True)
        n=int(groups.max())+1
        old=np.array([results["legacy",k] for k in keys])
        count=np.bincount(groups)
        rng=np.random.default_rng(PLAN["bootstrap"]["seed"])
        draws=rng.multinomial(n,np.full(n,1/n),size=10000)
        for arm in ("relational","l5","edit_tfidf","hybrid"):
            new=np.array([results[arm,k] for k in keys])
            delta=new-old
            boot=(draws@np.bincount(groups,weights=delta))/(draws@count)
            output.append({"candidates":int(size),"targeted_fraction":float(fraction),"arm":arm,
                       "mrr":float(new.mean()),"legacy_mrr":float(old.mean()),"delta_mean":float(delta.mean()),
                       "lower_95":float(np.quantile(boot,.025)),"upper_95":float(np.quantile(boot,.975)),
                       "families":n,"replicates":len(draws)})
    write_table(OUT/"retrieval_group_intervals.csv",output)


if __name__=="__main__":
    if (OUT/"behavior_predictions.csv").exists():
        behavior()
    if (OUT/"retrieval_queries.csv").exists():
        retrieval()
