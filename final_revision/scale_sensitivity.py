"""Exploratory sparse sensitivity with equal training block RMS."""

import argparse
import json
import os
import time

import numpy as np
from scipy.special import log_expit, softmax
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight

from common import OUT, PLAN, f1_from_confusion, index_and_folds, save_predictions, finished
from deltacode.extension_v1.design import matrices
from lexical import CACHE, vectorizer
from prediction import join, scaled


def normalize(array, train, target):
    fitted=scaled(array,train)
    rms=np.sqrt(np.mean(np.square(fitted[train]).sum(axis=1)))
    return fitted * (target / max(rms, 1e-12))


def fit(matrix, truth, train, validation, seed):
    result=[]
    samples=matrix[train]
    validation_samples=matrix[validation]
    weights=compute_sample_weight("balanced",truth[train])
    for alpha in (1e-5,1e-4,1e-3):
        model = SGDClassifier(loss="log_loss",alpha=alpha,max_iter=25,tol=None,
                              learning_rate="constant",eta0=.005,average=True,random_state=seed)
        model.fit(samples,truth[train],sample_weight=weights)
        score=float(f1_from_confusion(confusion_matrix(truth[validation],model.predict(validation_samples),
                                                       labels=np.arange(9))))
        result.append((score,model,{"alpha":alpha,"validation_macro_f1":score,"epochs":int(model.n_iter_)}))
    _,selected,receipt=max(result,key=lambda fit:fit[0])
    return selected,receipt,[z for _,_,z in result]


def run(seed):
    index,features=matrices()
    data=index_and_folds(seed,index)
    _,truth,before,_,_,_,train,validation,test=data
    docs=[]
    with CACHE.open() as stream:
        for i,line in enumerate(stream):
            sample,label,document,*_=json.loads(line)
            if sample!=index["sample_id"][i] or label!=index["label_value"][i]:
                raise ValueError("Lexical cache input mismatch")
            docs.append(document)
    text=vectorizer(split_tokens=True).fit(docs[i] for i in train).transform(docs)
    del docs
    rms=np.sqrt(text[train].power(2).sum()/len(train))
    rng=np.random.default_rng(PLAN["noise_seed"])
    blocks=(("lexical",None),("lexical_original",features["legacy_full"]),
            ("lexical_roles",features["legacy_relational"][:,180:]),("lexical_l5",features["l5"]),
            ("lexical_noise",rng.standard_normal(features["legacy_full"].shape,dtype=np.float32)))
    folder=OUT/"scale_sensitivity"/str(seed)
    for name,block in blocks:
        if finished(folder,"code",name):
            continue
        matrix=text if block is None else join(text,normalize(block,train,rms))
        started=time.monotonic()
        model,receipt,trials=fit(matrix,truth,train,validation,seed)
        probability=softmax(log_expit(model.decision_function(matrix[test])),axis=1)
        save_predictions(folder,"code",name,test,index,before,truth,truth,probability.argmax(axis=1),probability,
                         {"selected":receipt,"trials":trials,"baseline_text_rms":rms,"eta0":.005,
                          "seconds":time.monotonic()-started,"pbs_job":os.getenv("PBS_JOBID")})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("seed",type=int,choices=PLAN["seeds"])
    args=parser.parse_args()
    run(args.seed)
