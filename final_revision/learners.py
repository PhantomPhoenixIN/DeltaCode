"""Validation-stabilized MLP and sparse linear SVM sensitivity experiments."""

import argparse
from copy import deepcopy
import os
import time

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

from common import OUT, PLAN, f1_from_confusion, index_and_folds, save_predictions, finished
from deltacode.extension_v1.design import matrices
from lexical import token_documents, vectorizer
from prediction import join, scaled

INITIALIZATIONS = (211, 307, 503)
RATES = (.0005, .001)
MAX_EPOCH = 40
PATIENCE = 5


def mlp_fit(matrix, y, train, validation, init):
    best_model, best_score, chosen, histories = None, np.inf, None, []
    X_train, X_val = matrix[train].astype(np.float32), matrix[validation].astype(np.float32)
    for rate in RATES:
        model = MLPClassifier(hidden_layer_sizes=(64,), activation="relu", alpha=1e-3,
                              batch_size=1024, learning_rate_init=rate, random_state=np.random.RandomState(init))
        lowest = np.inf
        since = 0
        epochs = []
        start = time.monotonic()
        for epoch in range(1, MAX_EPOCH+1):
            model.partial_fit(X_train, y[train], classes=np.arange(9))
            p = model.predict_proba(X_val)
            loss = float(-np.log(np.maximum(p[np.arange(len(validation)),y[validation]],
                                            np.finfo(np.float32).eps)).mean())
            epochs.append({"epoch":epoch,"training_objective":float(model.loss_), "validation_log_loss":loss})
            if loss < lowest - 1e-5:
                lowest, since = loss, 0
                if loss < best_score:
                    best_model, best_score, chosen = deepcopy(model), loss, {"rate":rate,"epoch":epoch}
            else:
                since+=1
                if since >= PATIENCE:
                    break
        histories.append({"rate":rate,"epochs":epochs,"patience_stop":since>=PATIENCE,
                          "wall_seconds":time.monotonic()-start})
    return best_model, chosen, histories


def svm_fit(matrix, y, train, validation):
    options=[]
    for c in (.1,1.):
        model = LinearSVC(C=c, dual=False, max_iter=2000, tol=1e-4)
        model.fit(matrix[train],y[train])
        confusion=confusion_matrix(y[validation],model.predict(matrix[validation]),labels=np.arange(9))
        options.append((float(f1_from_confusion(confusion)),model))
    score,model=max(options,key=lambda item:item[0])
    calibration=CalibratedClassifierCV(FrozenEstimator(model),method="sigmoid")
    calibration.fit(matrix[validation],y[validation])
    return calibration, {"C":model.C,"validation_macro_f1":score,
                         "iterations":int(model.n_iter_),"calibration":"validation sigmoid"}


def run(seed, mode):
    index, features=matrices()
    data=index_and_folds(seed,index)
    _, y, before, _, _, _, train, validation, test=data
    static={name:scaled(features[key],train) for name,key in
            (("original","legacy_full"),("relational","legacy_relational"),("l5","l5"))}
    if mode!="mlp":
        documents=token_documents(index)[0]
        lexical=vectorizer(split_tokens=True).fit(documents[i] for i in train).transform(documents)
        del documents
    if mode=="svm":
        designs={**static,"lexical":lexical,"lexical_original":join(lexical,static["original"]),
                 "lexical_relational":join(lexical,static["relational"])}
        folder=OUT/"learner_sensitivity"/mode/str(seed)
        for name,matrix in designs.items():
            if finished(folder,"code",name):
                continue
            started=time.monotonic()
            model,info=svm_fit(matrix,y,train,validation)
            p=model.predict_proba(matrix[test])
            save_predictions(folder,"code",name,test,index,before,y,y,p.argmax(axis=1),p,
                             {"selected":info,"seconds":time.monotonic()-started,"pbs_job":os.getenv("PBS_JOBID")})
    elif mode=="mlp":
        for init in INITIALIZATIONS:
            folder=OUT/"learner_sensitivity"/mode/str(seed)/str(init)
            for name,matrix in static.items():
                if finished(folder,"code",name):
                    continue
                started=time.monotonic()
                model,selected,history=mlp_fit(matrix,y,train,validation,init)
                p=model.predict_proba(matrix[test])
                save_predictions(folder,"code",name,test,index,before,y,y,p.argmax(axis=1),p,
                                 {"selected":selected,"trials":history,"seconds":time.monotonic()-started,
                                  "initialization":init,"pbs_job":os.getenv("PBS_JOBID")})
    else:
        projection = TruncatedSVD(n_components=64,random_state=seed).fit(lexical[train])
        projected=scaled(projection.transform(lexical),train)
        designs={**static,"lexical_svd64":projected,
                 "lexical_svd64_plus_original":join(projected,static["original"])}
        for learner,model_type,grid in (
            ("histogram",HistGradientBoostingClassifier,[{"max_iter":100,"max_leaf_nodes":15,"early_stopping":False},
               {"max_iter":100,"max_leaf_nodes":31,"early_stopping":False}]),
            ("extra_trees",ExtraTreesClassifier,[{"n_estimators":96,"min_samples_leaf":2,"n_jobs":2},
               {"n_estimators":96,"min_samples_leaf":5,"n_jobs":2}]),
        ):
            folder=OUT/"learner_sensitivity"/learner/str(seed)
            for name,matrix in designs.items():
                if finished(folder,"code",name):
                    continue
                started=time.monotonic()
                models=[]
                for params in grid:
                    model=model_type(random_state=seed,**params).fit(matrix[train],y[train])
                    val=model.predict(matrix[validation])
                    models.append((float(f1_from_confusion(confusion_matrix(y[validation],val,labels=np.arange(9)))),model))
                score,model=max(models,key=lambda item:item[0])
                p=model.predict_proba(matrix[test])
                save_predictions(folder,"code",name,test,index,before,y,y,p.argmax(axis=1),p,
                                 {"selected":{"config":model.get_params(),"validation_macro_f1":score},
                                  "seconds":time.monotonic()-started,"pbs_job":os.getenv("PBS_JOBID")})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("svm","mlp","trees"))
    parser.add_argument("seed",type=int,choices=PLAN["seeds"])
    args=parser.parse_args()
    run(args.seed,args.mode)
