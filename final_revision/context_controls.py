"""Matched additions to a one-hot joint before-verdict and language context."""

import argparse

import numpy as np

from common import OUT, PLAN, index_and_folds
from deltacode.extension_v1.design import matrices
from prediction import join, predict_arm, scaled

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=PLAN["seeds"])
    args = parser.parse_args()
    index, features = matrices()
    data = index_and_folds(args.seed,index)
    before = data[2]
    language = data[5]
    train = data[-3]
    context_id = before * (language.max()+1) + language
    context = np.eye(int(context_id.max())+1)[context_id]
    folder = OUT/"prediction"/str(args.seed)
    predict_arm(folder,data,"known","context_matched",context,prepared=True)
    for label, name in (("original","legacy_full"),("relational","legacy_relational"),("l5","l5")):
        predict_arm(folder,data,"known",f"context_{label}",join(context,scaled(features[name],train)),prepared=True)
