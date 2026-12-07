"""Paired within-split permutation sensitivity with Holm adjustment by family."""

import numpy as np

from common import OUT, PLAN, f1_from_confusion, write_table
from inference import read_arm


def permutation(groups, actual, first, second, size, seed):
    _, inverse=np.unique(groups,return_inverse=True)
    n_groups=int(inverse.max())+1
    def confusion(predicted):
        return np.bincount(inverse*size*size+actual*size+predicted,
                           minlength=n_groups*size*size).reshape(n_groups,-1)
    a,b=confusion(first),confusion(second)
    original=float(f1_from_confusion(a.sum(axis=0).reshape(size,size))-
                   f1_from_confusion(b.sum(axis=0).reshape(size,size)))
    difference=(a-b).astype(float)
    rng=np.random.default_rng(seed)
    extreme=0
    n=10000
    for start in range(0,n,200):
        swaps=rng.integers(0,2,size=(min(200,n-start),n_groups),dtype=np.int8).astype(float)
        perturb=swaps@difference
        left=(a.sum(axis=0)-perturb).reshape(-1,size,size)
        right=(b.sum(axis=0)+perturb).reshape(-1,size,size)
        effects=np.abs(f1_from_confusion(left)-f1_from_confusion(right))
        extreme+=int(np.count_nonzero(effects>=abs(original)-1e-12))
    return original,(extreme+1)/(n+1)


def main():
    report=[]
    family=PLAN["primary_contrasts"]
    for seed in PLAN["seeds"]:
        fold=[]
        for setting,arm,baseline in family:
            folder=OUT/"prediction"/str(seed)
            if not all((folder/f"{setting}-{key}.json").is_file() for key in (arm,baseline)):
                continue
            records,y,first,_=read_arm(folder,setting,arm)
            check,_,second,_=read_arm(folder,setting,baseline)
            if any(records[key]!=check[key] for key in ("sample_id","group","actual")):
                raise ValueError("Unpaired predictions")
            observed,p=permutation(records["group"],y,first,second,9 if setting=="code" else 3,
                                   PLAN["bootstrap"]["seed"]+seed)
            fold.append({"seed":seed,"setting":setting,"arm":arm,"baseline":baseline,
                         "delta_macro_f1":observed,"p_exchangeability":p,
                         "expected_hypotheses_in_family":len(family)})
        # Reserve the full multiplicity budget even when some planned contrasts are missing.
        previous=0.0
        for i,row in enumerate(sorted(fold,key=lambda item:item["p_exchangeability"])):
            adjusted=min(1,max(previous,(len(family)-i)*row["p_exchangeability"]))
            report.append({**row,"holm_within_split":adjusted,"null":"paired group exchangeability sensitivity",
                           "permutations":10000})
            previous=adjusted
    if report:
        write_table(OUT/"conditional_permutation.csv",report)


if __name__=="__main__":
    main()
