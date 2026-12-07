"""Prioritize the prespecified edited-token complementarity contrast."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from common import DATASET, OUT, PLAN, index_and_folds, finished
from deltacode.extension_v1.design import matrices
from lexical import CACHE, vectorizer
from prediction import join, predict_arm, scaled


def run(seed):
    idx,designs=matrices()
    data=index_and_folds(seed,idx)
    train=data[-3]
    docs=[]
    with CACHE.open() as stream:
        for i,line in enumerate(stream):
            sample,label,doc,*_=json.loads(line)
            if sample!=idx["sample_id"][i] or label!=idx["label_value"][i]:
                raise ValueError("Lexical input identity mismatch")
            docs.append(doc)
    sparse=vectorizer(split_tokens=True).fit(docs[i] for i in train).transform(docs)
    del docs
    legacy=scaled(designs["legacy_full"],train)
    roles=scaled(designs["legacy_relational"][:,180:],train)
    l5=scaled(designs["l5"],train)
    del designs
    length=pq.read_table(DATASET,columns=["lengths"])["lengths"].combine_chunks().values.to_numpy().reshape(-1,3)
    noise=np.random.default_rng(PLAN["noise_seed"]).standard_normal(legacy.shape,dtype=np.float32)
    folder=OUT/"edited_primary"/str(seed)
    for setting, arms in (
        ("code", (("lexical",None),("lexical_original",legacy),("lexical_roles",roles),("lexical_l5",l5),
                  ("lexical_length",scaled(length,train)),("lexical_noise",scaled(noise,train)))),
        ("known", (("lexical",None),("lexical_original",legacy),("lexical_l5",l5))),
    ):
        for arm,block in arms:
            if not finished(folder,setting,arm):
                predict_arm(folder,data,setting,arm,sparse if block is None else join(sparse,block),prepared=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("seed",type=int,choices=PLAN["seeds"])
    args=parser.parse_args()
    run(args.seed)
