import csv

import json

import pickle

import sys

import time

from pathlib import Path

import numpy as np

from sklearn.model_selection import StratifiedKFold

from .span_filter import suitable

from .candidates import VERTICALS, NONE, report

from .runtime import work_directory

HERE = work_directory()

def original_scores(split):
    return np.load(HERE/'advanced_scores.npz')[split+'_probs'][:3].mean(axis=0)

def scores_from(name,split):
    return np.load(HERE/(name+'_scores.npz'))[split+'_probs'].mean(axis=0)

def fit_cached_meta(rows,parts,features):
    from lightgbm import LGBMClassifier
    from threadpoolctl import threadpool_limits

    y0,y1=parts[0]['labels'],parts[1]['labels']
    groups=parts[1]['groups']
    strata=[r['vertical']+str(r['target']!=NONE) for r in rows[1]]
    X0,X1,X2=features
    def new_model(seed):
        return LGBMClassifier(n_estimators=510,learning_rate=.032,num_leaves=24,min_child_samples=21,
                              subsample=.88,subsample_freq=1,colsample_bytree=.78,reg_lambda=2.5,
                              n_jobs=4,verbosity=-1,random_state=seed)

    model_seed=704
    oof=np.empty(len(y1),dtype=np.float32)
    with threadpool_limits(limits=4):
        for fit,held in StratifiedKFold(n_splits=5,shuffle=True,random_state=301).split(strata,strata):
            join=np.isin(groups,fit)
            validate=np.isin(groups,held)
            model=new_model(model_seed)
            model.fit(np.concatenate((X0,X1[join])),np.concatenate((y0,y1[join])))
            oof[validate]=model.predict_proba(X1[validate])[:,1]
        model=new_model(model_seed)
        model.fit(np.concatenate((X0,X1)),np.concatenate((y0,y1)))
        test=model.predict_proba(X2)[:,1]
    np.savez(HERE/'meta_scores.npz',val_probs=oof[None,:],test_probs=test[None,:])
