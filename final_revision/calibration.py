"""Validation-only probability calibration and selective metrics."""

import argparse
import json
import time
from math import ceil

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression

from common import OUT, PLAN, f1_from_confusion, index_and_folds, scores, write_table
from deltacode.extension_v1.design import matrices
from encoder import endpoints
from lexical import CACHE, vectorizer
from prediction import join, scaled


def calibration_gap(prob, truth, bins=15, mode="top"):
    size=prob.shape[1]
    def gap(confidence, hit, edge):
        assignment=np.minimum(np.searchsorted(edge,confidence,side="right")-1,len(edge)-2)
        weights=np.bincount(assignment,minlength=len(edge)-1)
        conf=np.bincount(assignment,weights=confidence,minlength=len(edge)-1)
        correct=np.bincount(assignment,weights=hit,minlength=len(edge)-1)
        return float(np.abs(conf-correct).sum()/len(confidence))
    if mode=="top":
        return gap(prob.max(axis=1),prob.argmax(axis=1)==truth,np.linspace(0,1,bins+1))
    values=[]
    for k in range(size):
        col=prob[:,k]
        edges=np.linspace(0,1,bins+1) if mode=="classwise" else np.r_[0,np.quantile(col,np.arange(1,bins)/bins),1]
        values.append(gap(col,truth==k,edges))
    return float(np.mean(values))


def profile(prob, truth):
    pred=prob.argmax(axis=1)
    conf=prob.max(axis=1)
    order=np.argsort(-conf,kind="stable")
    error=(pred[order]!=truth[order]).cumsum()
    risk=error/np.arange(1,len(order)+1)
    metrics=scores(truth,pred,prob,prob.shape[1])
    summary={key:metrics[key] for key in ("log_loss","brier","macro_f1","accuracy")}
    summary.update({"ece":calibration_gap(prob,truth),"classwise_ece":calibration_gap(prob,truth,mode="classwise"),
                    "adaptive_ece":calibration_gap(prob,truth,mode="adaptive"), "aurc":float(risk.mean())})
    curves=[]
    for c in (.1,.2,.3,.4,.5,.6,.7,.8,.9,1.):
        k=ceil(c*len(order))
        rows=order[:k]
        matrix=np.bincount(truth[rows]*prob.shape[1]+pred[rows],minlength=prob.shape[1]**2).reshape(prob.shape[1],-1)
        curves.append({"coverage":k/len(order),"risk":float(risk[k-1]),"macro_f1":float(f1_from_confusion(matrix))})
    reliability=[]
    for k in range(15):
        take=(np.minimum((conf*15).astype(int),14)==k)
        reliability.append({"bin":k,"n":int(take.sum()),"mean_confidence":float(conf[take].mean()) if take.any() else None,
                            "accuracy":float(np.mean(pred[take]==truth[take])) if take.any() else None})
    return summary,curves,reliability


def run(seed):
    index, features=matrices()
    data=index_and_folds(seed,index)
    _,y,before,after,_,language,train,val,test=data
    docs=[]
    with CACHE.open() as stream:
        for i,line in enumerate(stream):
            sample,label,changed,*_=json.loads(line)
            if index["sample_id"][i]!=sample: raise ValueError("Lexical cache rows disagree")
            docs.append(changed)
    lexical=vectorizer(split_tokens=True).fit(docs[i] for i in train).transform(docs)
    del docs
    posterior={}
    ext=scaled(features["l5"],train)
    static=scaled(features["legacy_full"],train)
    old,new,_,_=endpoints("graphcodebert",index)
    hybrid=join(scaled(new-old,train),ext)
    del old,new
    context=np.eye(12)[before*4+language]
    for setting,truth,arms in (
        ("code",y,{"original":static,"l5":ext,"edit_lexical":lexical,"encoder_l5":hybrid}),
        ("known",after,{"context":context,"context_l5":join(context,ext),
                         "prior_edit_lexical":join(np.eye(3)[before],lexical)}),
    ):
        for name,matrix in arms.items():
            start=time.monotonic()
            model=LogisticRegression(C=.1,max_iter=3000,tol=1e-4).fit(matrix[train],truth[train])
            z_val,z_test=model.decision_function(matrix[val]),model.decision_function(matrix[test])
            def objective(log_t):
                p=softmax(z_val/np.exp(log_t),axis=1)
                return float(-np.log(np.maximum(p[np.arange(len(val)),truth[val]],np.finfo(float).eps)).mean())
            fitted=minimize_scalar(objective,method="bounded",bounds=(-3,3))
            t=float(np.exp(fitted.x))
            posterior[setting,name]=(softmax(z_test,axis=1),softmax(z_test/t,axis=1),t,truth[test],time.monotonic()-start)
    metrics,curves,bins=[],[],[]
    for (setting,arm),(raw,adjusted,temp,actual,runtime) in posterior.items():
        for label,p in [("uncalibrated",raw),("temperature",adjusted)]:
            summary,risk,reliability=profile(p,actual)
            style={"seed":seed,"setting":setting,"arm":arm,"method":label,"temperature":1 if label=="uncalibrated" else temp}
            metrics.append({**style,**summary,"runtime_seconds":runtime})
            curves.extend({**style,**row} for row in risk)
            bins.extend({**style,**row} for row in reliability)
    write_table(OUT/"calibration"/str(seed)/"metrics.csv",metrics)
    write_table(OUT/"calibration"/str(seed)/"risk.csv",curves)
    write_table(OUT/"calibration"/str(seed)/"bins.csv",bins)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("seed",type=int,choices=PLAN["seeds"])
    args=parser.parse_args()
    run(args.seed)
