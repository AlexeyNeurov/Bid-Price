import csv

import json

import math

import os

import re

import sys

from pathlib import Path

import numpy as np

from sklearn.linear_model import LogisticRegression

from sklearn.model_selection import GroupKFold

from sklearn.pipeline import make_pipeline

from sklearn.preprocessing import StandardScaler

from . import judge as judge

from . import learned_judge as review

from .runtime import work_directory

HERE = work_directory()

NONE=judge.NONE

CATEGORY=judge.VERTICALS

TARGET_CUT={"Goods":.46,"Transport":.46,"Realty":.43,"Services":.36}

CURRENCY=re.compile(r"(?:[₽€$]|руб\w*|тыс\w*|млн\.?|лям\w*|[кртк]\.?)$",re.I)

FUNDING=re.compile(r"\b(?:бюджет\w*|сумм\w*|улож\w*|рассчитыва\w*|на руках|выдел\w*|не больше|не более)\b",re.I)

OFFER=re.compile(r"\b(?:забер\w*|беру|куплю|отдам|готов\w*|договор\w*|сойд[её]мся|устро\w*|возьм\w*)\b",re.I)

DISAVOW=re.compile(r"\b(?:не готов\w*|не потяну|не осилю|не устраива\w*|дорого|дороговато|не подойд\w*)\b",re.I)

OTHER=re.compile(r"\b(?:предложили|брала?|наш[её]л\w*|достав\w*|скидк\w*|доплат\w*|в объявлен\w*|окончательн\w*|уже заказ\w*)\b",re.I)

NEGATE=re.compile(r"\b(?:сантиметр\w*|мм|человек\w*|часов|минут|адрес|год\w*|марта|июл\w*|сентябр\w*|этаж\w*)\b",re.I)

def local_tags(row,name,variant):
    evidence=[]
    messages=row["messages"]
    for _,turn,start,end,_ in variant["locations"]:
        body=messages[turn].get("text") or ""
        left,right=body[max(0,start-42):start],body[end:end+46]
        context=left+" PRICE "+right
        immediate=next((m.get("text") or "" for m in messages[turn-1::-1] if m["side"]), "") if turn else ""
        evidence.append((bool(FUNDING.search(context)),bool(OFFER.search(context)),bool(DISAVOW.search(context)),
                         bool(OTHER.search(context)),bool(NEGATE.search(right)),
                         bool(FUNDING.search(immediate)),len(body)<20,
                         bool(re.search(r"\b(?:за|до|на)\s*$",left,re.I))))
    return np.max(evidence,axis=0).tolist()

def features(split,require_binary=True):
    rows,base,tasks=review.load_context(split)
    multi=review.get_saved(split,"multi")
    binary=review.get_saved(split,"binary")
    all_inputs, ids, names = [],[],[]
    for i,(selected,variants,old,veto) in tasks.items():
        if i not in multi or require_binary and i not in binary:
            continue
        row=rows[i]
        picked=multi[i]["winner"]
        logits=multi[i]["log"]
        proof=binary[i]["proof"] if require_binary else {}
        min_p=max(logits.values(),default=0)-10
        none_score=logits.get(NONE,min_p)
        top=max((option["base"] for option in variants.values()),default=0)
        expert=max((option["full"] for option in variants.values()),default=0)
        for option in selected:
            x=variants[option]
            candidate_log=logits.get(option,min_p)
            bin_score=proof.get(option,0.)
            value=max(loc[4] for loc in x["locations"])
            features=[
                *[row["vertical"]==v for v in CATEGORY], option==old,old==NONE, veto,
                x["base"],top,x["base"]-top,
                judge.logit(x["full"]),judge.logit(x["shallow"]),judge.logit(x["hard"]),
                x["full"]-expert,
                picked==option,picked==NONE,float(np.clip(candidate_log-none_score,-12,12)),
                float(np.clip(candidate_log,-12,0)),float(np.clip(none_score,-12,0)),
                bin_score,option in proof,proof.get(old,0.),
                len(selected),len(x["turns"]),len(option),bool(CURRENCY.search(option)),
                math.log1p(value) if value>=0 else 0,
                max(x["turns"])/max(len(row["messages"]),1),
                *local_tags(row,option,x),
            ]
            ids.append(i)
            names.append(option)
            all_inputs.append(features)
    input_data=np.asarray(all_inputs,dtype=np.float32)
    return rows,base,input_data,np.asarray(ids,dtype=int),np.array(names,dtype=object)

def estimator():
    return make_pipeline(StandardScaler(),LogisticRegression(C=.12,max_iter=400,solver="liblinear"))

def decide(split,p,weight,style,base_override=None,flow="both"):
    rows,base,x,ids,names=split
    start=base if base_override is None else base_override
    raw=x[:,7]
    modified=start.copy()
    cut=np.asarray([judge.logit(TARGET_CUT[rows[i]["vertical"]]) for i in ids])
    specialized=np.log(np.clip(p,1e-5,1-1e-5)/np.clip(1-p,1e-5,1-1e-5))-cut
    mix=raw*(1-weight)+specialized*weight
    cursor=0
    while cursor<len(ids):
        nextpos=cursor+1
        i=ids[cursor]
        while nextpos<len(ids) and ids[nextpos]==i:
            nextpos+=1
        eligible=style=="full" or style=="services" and rows[i]["vertical"]=="Services"
        if eligible and modified[i]!=NONE and modified[i] not in names[cursor:nextpos]:
            eligible=False
        if eligible:
            pick=cursor+int(np.argmax(mix[cursor:nextpos]))
            target=names[pick] if mix[pick]>0 else NONE
            compatible=flow=="both" or flow=="add" and start[i]==NONE or flow=="drop" and target==NONE
            if compatible:
                modified[i]=target
        cursor=nextpos
    return modified
