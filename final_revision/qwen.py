"""Validation-selected endpoints, L5 fusion, and temperature on the pinned Qwen pilot."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from calibration import profile
from common import DATASET, OUT, PLAN, ROOT, index_and_folds, save_predictions, write_table
from deltacode.extension_v1.design import matrices
from deltacode.extension_v1.hybrid_pilot import CONFIG as PILOT_CONFIG, decoder_endpoints
from deltacode.pbs import atomic_json, file_digest
from prediction import fit_path, join, scaled


def run(config_path):
    pilot=json.loads(PILOT_CONFIG.read_text())
    index,static=matrices()
    n=len(index["sample_id"])
    sampled=np.sort(np.random.default_rng(pilot["sample_seed"]).choice(n,size=pilot["sample_rows"],replace=False))
    old,new,receipt=decoder_endpoints(config_path,pilot,index,sampled)
    meta={name:[values[i] for i in sampled] for name,values in index.items()}
    signed=new-old
    lengths=pq.read_table(DATASET,columns=["lengths"])["lengths"].combine_chunks().values.to_numpy().reshape(-1,3)[sampled]
    results=[]
    for seed in PLAN["seeds"]:
        data=index_and_folds(seed,index)
        _,y,before,after,_,language,train,val,test=data
        local_map=np.full(n,-1)
        local_map[sampled]=np.arange(len(sampled))
        def local(ids):
            return local_map[ids][local_map[ids]>=0]
        train,val,test=(local(ids) for ids in (train,val,test))
        y,before=y[sampled],before[sampled]
        options=[("before",old),("after",new),("signed",signed),
                 ("absolute",np.abs(signed)),("product",old*new),("concat",join(old,new)),
                 ("concat_with_delta",join(old,new,signed))]
        best=None
        candidates=[]
        for name,matrix in options:
            design=scaled(matrix,train)
            model,selected,fixed,trials=fit_path(design,y,train,val)
            score=selected["validation_macro_f1"]
            candidates.append({"name":name,"selected":selected})
            if best is None or score>best[0]:
                best=score,model,design,name,selected,{"trials":trials}
        folder=OUT/"qwen"/config_path.stem/str(seed)
        folder.mkdir(parents=True,exist_ok=True)
        atomic_json(folder/"endpoint_selection.json",{"chosen":best[3],"candidates":candidates,
                     "pilot_manifest":file_digest(PILOT_CONFIG),"embedding_receipt_sha256":receipt})
        borrowed=best[2]
        l5=scaled(static["l5"][sampled],train)
        arms=[("embedding",best[1],borrowed,best[4],best[5]["trials"])]
        for name,values in (("length",lengths),("original",static["legacy_full"][sampled]),
                            ("relational",static["legacy_relational"][sampled]),
                            ("l5",static["l5"][sampled]),
                            ("noise",np.random.default_rng(PLAN["noise_seed"]).standard_normal(l5.shape))):
            matrix=join(borrowed,scaled(values,train))
            model,selected,_,trials=fit_path(matrix,y,train,val)
            arms.append((name,model,matrix,selected,trials))
        for name,model,matrix,selected,trials in arms:
            logits_val=model.decision_function(matrix[val])
            logits_test=model.decision_function(matrix[test])
            def objective(log_temp):
                probability=softmax(logits_val/np.exp(log_temp),axis=1)
                return float(-np.log(np.clip(probability[np.arange(len(val)),y[val]],1e-15,1)).mean())
            temp=float(np.exp(minimize_scalar(objective,method="bounded",bounds=(-3,3)).x))
            for stage,temperature in (("raw",1.),("calibrated",temp)):
                probability=softmax(logits_test/temperature,axis=1)
                save_predictions(folder,"code",f"{name}_{stage}",test,meta,before,y,y,probability.argmax(axis=1),
                    probability,{"selected":selected,"trials":trials,"endpoint_choice":best[3],"temperature":temperature,
                                 "pbs_job":os.getenv("PBS_JOBID")})
                summary,_,_=profile(probability,y[test])
                results.append({"seed":seed,"baseline_endpoint":best[3],"arm":name,"probability":stage,
                                "temperature":temperature,**summary})
    write_table(OUT/"qwen"/config_path.stem/"metrics.csv",results)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("config",type=Path)
    run(parser.parse_args().config)
