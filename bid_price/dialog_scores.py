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

from . import candidates as solve

from .runtime import work_directory

HERE = work_directory()

NONE=judge.NONE

def as_cases(indices, rows, dataset, base):
    result=[]
    records=dataset["records"]
    bounds=dataset["bounds"]
    for i,row in enumerate(rows):
        prices={}
        for j in indices[i]:
            record=records[j]
            text,turn=record[:2]
            if text not in prices:
                prices[text]={"v":[float(base[j])]*4,"turns":{turn}}
            else:
                prices[text]["turns"].add(turn)
                if base[j]>prices[text]["v"][0]:
                    prices[text]["v"]=[float(base[j])]*4
        result.append(prices)
    return result

def group_data(split):
    if split=="holdout":
        with (HERE/"semantic_holdout.pkl").open("rb") as f:
            matrix=pickle.load(f)
        rows=matrix[0][1]
        data=matrix[1][1]
        values=matrix[3].mean(axis=0)
        links=matrix[4].mean(axis=0)
        category=np.array([judge.VERTICALS.index(r["vertical"]) for r in rows])[data["groups"]]
        w=np.array([.75,1,.5,0])[category]
        base=(1-w)*values+w*links
        score=np.load(HERE/"dialog_rank_holdout.npz")
        veto={}
    else:
        rows,cases=judge.load(split)
        position={"val":1,"test":2}[split]
        with (HERE/"advanced_features.pkl").open("rb") as f:
            matrix=pickle.load(f)
        assert [x["chat_id"] for x in matrix[0][position]]==[x["chat_id"] for x in rows]
        data=matrix[1][position]
        score=np.load(HERE/"dialog_rank_scores.npz")
        veto=judge.load_judged(split)
    bounds=data["bounds"]
    records=data["records"]
    indices=[[j for j in range(bounds[i],bounds[i+1]) if judge.suitable(records[j][0])]
             for i in range(len(rows))]
    if split=="holdout":
        cases=as_cases(indices,rows,data,base)
    post=score[split]
    reject=score[split+"_none"]
    options=[]
    for i,(r,choices,candidates) in enumerate(zip(rows,cases,indices)):
        by_span={}
        for j in candidates:
            name=records[j][0]
            by_span[name]=by_span.get(name,0)+float(post[j])
        cut=judge.THRESHOLDS[r["vertical"]]
        item=veto.get(i)
        shift=1.35 if item and item["selection"]==NONE else 0
        names=judge.rank_case(choices)
        ours=np.array([judge.logit(choices[name]["v"][0])-judge.logit(cut)-shift for name in names])
        cutoff=max(float(reject[i]),1e-8)
        theirs=np.array([math.log(max(by_span[name],1e-8)/cutoff) - judge.logit(cut) - shift
                         for name in names])
        old=judge.policy(choices,cut,item,1.35,"removes")
        options.append((names,ours,theirs,old))
    return rows,options

def infer(options,mode,weight,offset):
    predictions=[]
    for names,ours,theirs,old in options:
        if not names or mode=="base":
            predictions.append(old)
            continue
        if mode=="rank-only" and old==NONE:
            predictions.append(NONE)
            continue
        new=(1-weight)*ours+weight*theirs
        if mode=="gate":
            i=int(np.argmax(ours))
        else:
            i=int(np.argmax(new))
        predictions.append(names[i] if new[i]>=offset or mode=="rank-only" else NONE)
    return np.array(predictions,dtype=object)
