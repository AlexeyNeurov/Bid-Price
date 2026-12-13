import pickle

import sys

import time

import numpy as np

from lightgbm import LGBMClassifier

from threadpoolctl import threadpool_limits

from . import price_rescue as cues

from . import relation as relation

from .judge import HERE

def data(split):
    if split=="main":
        with (HERE/"advanced_features.pkl").open("rb") as file:
            rows,parts,base,text=pickle.load(file)
        stats=relation.setup_feature_additions(rows,parts)
        context=[np.column_stack((x,z)) for x,z in zip(base,stats)]
        raw=text[0]
    else:
        with (HERE/"semantic_holdout.pkl").open("rb") as file:
            rows,parts,context,*_=pickle.load(file)
        raw=context[0][:,356:362]
    extra=[cues.features(r,p) for r,p in zip(rows,parts)]
    inputs=[np.column_stack((x,z)) for x,z in zip(context,extra)]
    return rows,parts,inputs,extra,raw

def train(split):
    rows,parts,x,extra,raw=data(split)
    y=parts[0]["labels"]
    vertical=np.array([r["vertical"] for r in rows[0]])[parts[0]["groups"]]
    local=raw[:,[0,1,4,5]].mean(axis=1)
    confidence=1/(1+np.exp(-local.clip(-25,25)))
    difficulty=np.where(y,1-confidence,confidence)
    evidence=extra[0]
    explicit=(evidence[:,28]+evidence[:,34]+evidence[:,36]+evidence[:,55]+evidence[:,56])>0
    uncommon=evidence[:,39]>0
    domain=np.where(vertical=="Services",3.2,1.0)
    weights=[
        domain * (1.+3.*difficulty**1.5) * (1.+.65*explicit+.40*uncommon),
        domain * (1.+4.*(y*difficulty**2)) * (1.+.35*explicit),
    ]
    output=[]
    with threadpool_limits(limits=4):
        for i,weight in enumerate(weights):
            t=time.monotonic()
            model=LGBMClassifier(n_estimators=510,learning_rate=.033,num_leaves=(26 if i==0 else 20),
                                 min_child_samples=21,subsample=.87,subsample_freq=1,colsample_bytree=.79,
                                 reg_lambda=2.5,n_jobs=4,verbosity=-1,random_state=192+i)
            model.fit(x[0],y,sample_weight=weight)
            output.append([model.predict_proba(z)[:,1] for z in x[1:]])
            print(split,i,"hard cases",round(time.monotonic()-t,1),flush=True)
    if split=="main":
        np.savez(HERE/"price_hard_main.npz",val=np.stack([m[0] for m in output]),test=np.stack([m[1] for m in output]))
    else:
        np.savez(HERE/"price_hard_holdout.npz",holdout=np.stack([m[0] for m in output]))
