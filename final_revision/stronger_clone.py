"""Conservative published-graph clone grouping with exact endpoint audit."""

from collections import Counter
import csv

import numpy as np
import pyarrow.parquet as pq

from common import DATASET, OUT, PLAN, index_and_folds, write_table
from confirmatory_inventory import publishers_groups
from deltacode.codenet import Groups
from deltacode.extension_v1.design import matrices
from deltacode.pbs import atomic_json
from prediction import predict_arm
from splits import intersection_counts, overlap


def run():
    index,features=matrices()
    data_meta=pq.read_table(DATASET,columns=["sample_id","problem_id","author_group_id","pair_hash"]).to_pydict()
    if data_meta["sample_id"]!=index["sample_id"]:
        raise ValueError("Input metadata mismatch")
    publishers,count=publishers_groups()
    groups=Groups()
    for old, problem in sorted(set(zip(index["split_group_id"],data_meta["problem_id"]))):
        groups.union(f"h:{old}",f"p:{publishers.find(problem)}")
    augmented=np.array([groups.find(f"h:{old}") for old in index["split_group_id"]])
    _,inverse,sizes=np.unique(augmented,return_inverse=True,return_counts=True)
    summary={"publisher_edges":count,"augmented_components":len(sizes),"largest_component":int(sizes.max()),
             "largest_fraction":float(sizes.max()/len(augmented)),
             "scope":"Conservative problem grouping by all publisher clone-graph links plus existing frozen groups."}
    results=[]
    audits=[]
    jobs=[]
    for seed in PLAN["seeds"]:
        data=index_and_folds(seed,index)
        original=np.empty(len(augmented),dtype=np.int8)
        for part,ids in enumerate(data[-3:]):
            original[ids]=part
        divide=np.bincount(inverse*3+original,minlength=len(sizes)*3).reshape(-1,3).argmax(axis=1)
        augmented_fold=np.where(divide[inverse]==original,original,-1)
        if overlap(augmented,augmented_fold):
            raise ValueError("Publisher-merged component crosses partitions")
        authors=np.asarray(data_meta["author_group_id"])
        uniq, author_idx=np.unique(authors,return_inverse=True)
        eligible=augmented_fold>=0
        author_count=np.bincount(author_idx[eligible]*3+augmented_fold[eligible],
                                minlength=len(uniq)*3).reshape(-1,3)
        author_keep=author_count.argmax(axis=1)
        strict=np.where(author_keep[author_idx]==augmented_fold,augmented_fold,-1)
        for label,fold in (("publisher_clone_purged",augmented_fold),("publisher_clone_author_purged",strict)):
            audits.append({"seed":seed,"protocol":label,"retained_fraction":float(np.mean(fold>=0)),
                           "recorded_group_overlap":overlap(augmented,fold),"author_overlap":overlap(authors,fold),
                           "problem_overlap":overlap(np.asarray(data_meta["problem_id"]),fold),
                           "pair_overlap":overlap(np.asarray(data_meta["pair_hash"]),fold),
                           **{p:intersection_counts(np.asarray(index[f"{h}_hash_before"]),
                                                     np.asarray(index[f"{h}_hash_after"]),fold)
                              for p,h in (("raw_endpoints","source"),("normalized_endpoints","normalized"))}})
            parts=[np.flatnonzero(fold==i) for i in range(3)]
            for name,rows in zip(("train","validation","test"),parts):
                results.append({"seed":seed,"protocol":label,"partition":name,"retained":len(rows),
                                **dict(zip([f"label_{i}" for i in range(9)],np.bincount(data[1][rows],minlength=9)))})
            if all(len(rows)>100 and len(np.unique(data[1][rows]))==9 for rows in parts):
                jobs.append((OUT/"stronger_clone"/label/str(seed),(*data[:-3],*parts)))
    atomic_json(OUT/"stronger_clone_audit.json",{**summary,"partitions":audits})
    write_table(OUT/"stronger_clone_support.csv",results)
    for folder,data in jobs:
        if folder.name=="42":
            for name,feature in (("original","legacy_full"),("relational","legacy_relational")):
                predict_arm(folder,data,"code",name,features[feature])


if __name__=="__main__":
    run()
