import csv

import json

import math

import os

import pickle

import sys

from pathlib import Path

import numpy as np

from sklearn.model_selection import StratifiedKFold

from . import judge as judge

from .dialog_scores import group_data,infer

from .runtime import work_directory

HERE = work_directory()

NONE=judge.NONE

def data(split):
    rows,items=group_data(split)
    current=infer(items,"joint",.10,0.)
    if split=="holdout":
        with (HERE/"semantic_holdout.pkl").open("rb") as stream:
            parts=pickle.load(stream)[1]
        part=parts[1]
        model_file="price_rescue_holdout.npz"
        veto={}
    else:
        with (HERE/"advanced_features.pkl").open("rb") as stream:
            parts=pickle.load(stream)[1]
        part=parts[1 if split=="val" else 2]
        model_file="price_rescue_main.npz"
        veto=judge.load_judged(split)
    scores=np.load(HERE/model_file)[split]
    chosen=[]
    for i, (names,primary,second,_) in enumerate(items):
        by_span={}
        for j in range(part["bounds"][i],part["bounds"][i+1]):
            span=part["records"][j][0]
            if span not in by_span:
                by_span[span]=scores[:,j]
            else:
                by_span[span]=np.maximum(by_span[span],scores[:,j])
        if not names:
            chosen.append((names,primary,np.zeros((3,0)),False))
            continue
        merged=.90*primary+.1*second
        evidence=np.array([by_span[name] for name in names]).T
        gated=bool(veto.get(i) and veto[i]["selection"]==NONE)
        chosen.append((names,merged,evidence,gated))
    return rows,current,chosen

REFERENCE=("base","all","all",0,0)

RULES=[REFERENCE]

RULES += [("rescue",scope,source,cut,veto) for scope in ("all","services")
          for source in ("full","short","all") for cut in (.40,.52,.65,.78,.9)
          for veto in (0,1)]

RULES += [("mix",scope,source,w,0.) for scope in ("all","services") for source in ("full","all")
          for w in (.1,.2,.4)]
