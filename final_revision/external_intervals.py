"""Issue-component bootstrap for SWE-bench average-precision changes."""

from collections import defaultdict
import csv

import numpy as np

from common import OUT,PLAN,write_table


def average_precision_rows(y,p,weights):
    order=np.argsort(-p,kind="stable")
    ordered=y[order]
    # Summarize each tied score at its last index as in threshold-based AP.
    thresholds=np.flatnonzero(np.r_[p[order][1:]!=p[order][:-1],True])
    hits=(weights[:,order]*ordered).cumsum(axis=1)[:,thresholds]
    selected=weights[:,order].cumsum(axis=1)[:,thresholds]
    precision=np.divide(hits,selected,out=np.zeros_like(hits),where=selected>0)
    recalls=np.divide(hits,hits[:,-1:],out=np.zeros_like(hits),where=hits[:,-1:]>0)
    increments=np.diff(recalls,axis=1,prepend=0)
    return (increments*precision).sum(axis=1)


def main():
    fits=defaultdict(list)
    with (OUT/"swe_predictions.csv").open() as stream:
        for row in csv.DictReader(stream):
            fits[row["protocol"],row["fold"],row["arm"]].append(row)
    result=[]
    for protocol,fold in sorted({key[:2] for key in fits}):
        ref=fits[protocol,fold,"length"]
        labels=np.array([int(row["label"]) for row in ref])
        _,cluster=np.unique([row["group"] for row in ref],return_inverse=True)
        G=int(cluster.max()+1)
        random=np.random.default_rng(PLAN["bootstrap"]["seed"])
        weights=random.multinomial(G,np.full(G,1/G),size=10000)[:,cluster].astype(float)
        mass=weights@labels
        valid=(mass>0)&(mass<weights.sum(axis=1))
        use=weights[valid]
        orig=average_precision_rows(labels,np.array([float(r["probability"]) for r in ref]),use)
        for name in ("original","relational","l5_file_aggregation","edit_lexical","lexical_plus_original"):
            selected=fits[protocol,fold,name]
            if [(x["issue"],x["generator"],x["group"],x["label"]) for x in ref] != [
                (x["issue"],x["generator"],x["group"],x["label"]) for x in selected]:
                raise ValueError("Candidate prediction order differs")
            gain=average_precision_rows(labels,np.array([float(r["probability"]) for r in selected]),use)-orig
            if len(gain):
                result.append({"protocol":protocol,"fold":fold,"arm":name,"issues":len({r["issue"] for r in ref}),
                               "components":G,"valid_draws":len(gain),"gain_lower":float(np.quantile(gain,.025)),
                               "gain_upper":float(np.quantile(gain,.975))})
    write_table(OUT/"swe_ap_intervals.csv",result)


if __name__=="__main__":
    main()
