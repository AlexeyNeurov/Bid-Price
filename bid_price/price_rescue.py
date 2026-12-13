import math

import pickle

import re

import sys

import time

from pathlib import Path

import numpy as np

from catboost import CatBoostClassifier

from lightgbm import LGBMClassifier

from threadpoolctl import threadpool_limits

from . import relation as relation

from .judge import HERE, NONE, VERTICALS

BREAK = re.compile(r'[!?;\n]|(?<!\d)[.,](?!\d)')

DIGITS = re.compile(r'\d+')

ESCAPE = re.compile(r'\\u[0-9a-f]{4}|<[^>]{1,60}>', re.I)

OTHER_NUMBER = re.compile(r'\d')

MONTH = r'(?:январ\w*|феврал\w*|март\w*|апрел\w*|ма[йяе]|июн\w*|июл\w*|август\w*|сентябр\w*|октябр\w*|ноябр\w*|декабр\w*)'

MONEY_RE = re.compile(r'(?:₽|€|\$|руб(?:\.|л\w*)?|\b(?:тыс\w*|млн\.?|лям\w*|миллион\w*)|\d\s*(?:[кт]|т\.р\.?|р\.?))$',re.I)

CUE_PATTERNS = {
    "funds": r'\b(?:бюджет\w*|предел\w*|рас[с]?читыва\w*|расч[её]т\w*|думал\w*|могу (?:набрат\w*|потрат\w*|выдел\w*|позвол\w*)|набрат\w*|улож\w*|не (?:больше|дороже|более)|потолок|на руках|по деньгам|хват\w*|(?:в|на) сумм\w*|тысяч на)\b',
    "offer": r'\b(?:куплю|бер[уеё]м?|возьм\w*|отда(?:м|дите|шь)|отдать|забер\w*|готов\w* (?:дать|отдать|заплати\w*)|уступ\w*|закажу|предлагаю|заплат\w*|заключ\w*|сдела(?:йте|ете|ю)|договор\w*|сойд[её]мся)\b',
    "ask_budget": r'\b(?:какой бюдж\w*|какая сумм\w*|какую сумм\w*|по бюджету|по цене|на скольк\w* рассчитыва\w*|за скольк\w* готов\w*|скольк\w* (?:планиру\w*|готов\w*|хотел\w*|да[ёе]те|предлаг\w*|можете)|к какой цене|цену (?:предлаг\w*|назовите)|крайн\w* цен\w*)\b',
    "ask_schedule": r'\b(?:когда|на какую дату|на какое число|во скольк\w*|дата|во вторник|какого числа|на какой день|к скольки|слот|(?:ваш[еа]?|какое) имя|зовут|(?:есть|свободн\w*|какие) окошк\w*)\b',
    "ask_amount": r'\b(?:скольк\w* (?:человек|лет|час\w*|метр\w*|штук|дет\w*|кг)|какие размер\w*|габарит\w*|какой (?:размер|пробег|вес|год)|скольк\w* по (?:времени|площади))\b',
    "quote": r'\b(?:это (?:цена|за|окончательн\w*)|скольк\w* стоит|какая цена|в объявлен\w*|по прайсу|назвали|ваша цен\w*|итого|всё верно|верно ли|получается|ценник|в итоге)\b',
    "reserve": r'\b(?:запис\w*|брон\w*|окошк\w*|сеанс\w*|засел\w*|расписани\w*|врем[яе]н\w*|заняти\w*|перенес\w*|назнач\w*)\b',
    "refuse": r'\b(?:дороговато|дорого|не готов\w*|не потяну|не осил\w*|не могу|не подходит|не устраива\w*|черезчур|не соглас\w*|не вариант)\b',
    "other_purchase": r'\b(?:наш[её]л\w*|брал\w*|покупал\w*|уехал\w*|уже (?:куп\w*|вз\w*|заказ\w*|прода\w*)|в другом месте|у другого|у других|предложили|рынок|на рынке|продавал\w*)\b',
    "extras": r'\b(?:сверху|доплат\w*|достав\w*|пересыл\w*|залог\w*|материал\w*|скидк\w*|коммунал\w*|комисси\w*|аванс|предоплат\w*)\b',
    "date_units": r'\b(?:\d+\s+'+MONTH+r'|понедельник|вторник|среду|четверг|пятниц\w*|суббот\w*|воскресен\w*|утром|вечером|час\w*|минут\w*|через)\b',
    "service_rate": r'\b(?:за|в|на|по)\s+(?:час\w*|день|сутки|месяц\w*|год\w*|кило\w*|кг|квадрат\w*|метр\w*|штуку|работу|слайд\w*|человека)\b',
    "reverse": r'\b(?:выкуп\w*|скуп\w*|продам|продать|продаю|бер[её]те|отдам|вы покупа\w*|мне за него)\b',
    "respond": r'\b(?:в (?:такую|эту) (?:сумм\w*|цен\w*|бюджет\w*)|дорого|подойд\w*|устро\w*|соглас\w*|по рукам|округл\w*|минимальн\w*|не (?:смогу|отдам|влез\w*))\b',
    "computation": r'\b(?:подсч\w*|итог\w*|сложить|счита\w*|плюс|прибав\w*|входит|включен\w*)\b',
}

CUES={k:re.compile(v, re.I) for k,v in CUE_PATTERNS.items()}

SHAPES = tuple(re.compile(t,re.I) for t in (
    r'\b(?:за|на|до|по|от)\s*$', r'\b(?:за|бюджет|до|пределах|около|на|от|\+/-)[ :\t]*(?:около\s+)?$',
    r'\b(?:доплат\w*|достав\w*|скид\w*|сверху|за\s+материал\w*)[ :\t]*(?:на\s+)?$',
    r'^\s*[-–—,\.]?\s*(?:\+|плюс)\s*(?:ку\b|к/у\b|коммунал\w*|достав\w*|расход\w*|материал\w*)',
    r'^\s*[,.]?\s*(?:верно|окончательно|это\s+край|это\s+последн\w*|всё верно|так\??|правильно)',
    r'^\s*[,.]?\s*(?:не\s+смогу|не\s+потян\w*|дорого|дороговато|дороже)\b',
    r'^\s*[,.]?\s*(?:подойд\w*|устро\w*|сдела\w*|смож\w*|договор\w*|поед\w*|забер\w*|беру)\b',
    r'^\s*(?:[.,?]+\s*)?(?:(?:в|на)\s+)?(?:\d+\s+'+MONTH+r'|час\w*|минут\w*|лет\b|кг\b|мм\b|см\b|метр\w*\b|кв[.]?\s*[м.]|штук\w*)',
    r'^\s*(?:[.,;?!]*\s*)?(?:в|на|к)\s+\d{1,2}\s+'+MONTH+r'\b',
    r'^\s*(?:[,.]?\s*)?(?:бюджет\w*|потолок|максимум|предел\w*|согласн\w*)\b',
    r'^\s*(?:[,.]?\s*)?(?:в|за|на|ха)\s+(?:сутки|месяц|день|час|слайд|штук\w*)\b',
    r'^(?:[\s,.!?]*(?:добрый день|доброе утро|привет|приветствую|здравствуйте|здравствуй)[\s,.!]*(?:бюджет\s*)?)*[\s,.!]*$',
))

def remove_noise(text):
    return ESCAPE.sub(lambda m:" "*len(m[0]),text)

def features(rows,part):
    feature=[]
    bounds=part["bounds"]
    records=part["records"]
    for i,r in enumerate(rows):
        if bounds[i]==bounds[i+1]:
            continue
        msgs=[(m["side"] is True,remove_noise(m.get("text") or "")) for m in r["messages"]]
        for j in range(bounds[i],bounds[i+1]):
            span,turn,left,right,value=records[j]
            msg=msgs[turn][1]
            before,after=msg[:left],msg[right:]
            start=BREAK.split(before)[-1][-100:]
            end=BREAK.split(after)[0][:110]
            local=start+" PRICE "+end
            last_sales=[s for seller,s in msgs[:turn] if seller and s.strip()][-2:]
            following=[s for seller,s in msgs[turn+1:] if seller and s.strip()][:2]
            prev=last_sales[-1] if last_sales else ""
            nxt=following[0] if following else ""
            number_groups=DIGITS.findall(span)
            amount=math.log1p(value) if value>=0 else 0
            reserve=bool(CUES["reserve"].search(local))
            because=bool(CUES["funds"].search(local))
            seller_budget=bool(CUES["ask_budget"].search(prev))
            seller_setup=bool(CUES["ask_schedule"].search(prev) or CUES["ask_amount"].search(prev))
            buyer_date=bool(CUES["date_units"].search(end))
            leftover=len((before+after).strip())
            clean_before=SHAPES[11].fullmatch(before) is not None
            same_number=bool(number_groups and number_groups[0] in DIGITS.findall(prev))
            snippets=(start,end,prev[:260],nxt[:260])
            directions=[start,start,start,end,end,end,end,end,end,end,end,before]
            numeric=[
                amount,len(number_groups),left,right,len(msg),turn,len(msgs)-turn-1,
                len(start),len(end),len(prev),len(nxt),leftover,
                len(DIGITS.findall(before)),len(DIGITS.findall(after)),len(DIGITS.findall(prev)),
                len(DIGITS.findall(nxt)),sum(c.isalpha() for c in span),sum(c.isdigit() for c in span),
                sum(c.isalpha() for c in before),sum(c.isalpha() for c in msg),
                span.isdigit(),left==0,clean_before,leftover<3,leftover<26,
                bool(MONEY_RE.search(span)),buyer_date, reserve, seller_budget,seller_setup,
                same_number,because and reserve,clean_before and buyer_date,clean_before and reserve,
                clean_before and seller_budget,clean_before and seller_setup,
                seller_budget and not seller_setup, same_number and bool(CUES["quote"].search(local)),
                bool(re.search(r'\d\s*:\s*$',before) or re.match(r'\s*:\s*\d',after)),
                bool(re.search(r" {2,}|\.\s+\d",span)),bool(re.search(r'\+\s*(?:ку|коммунал)',span,re.I)),
                not bool(OTHER_NUMBER.search(msg[left:right])), '?' in msg,
            ]
            numeric.extend(bool(k.search(t)) for k,t in zip(SHAPES,directions))
            for k in CUES.values():
                numeric.extend(bool(k.search(t)) for t in snippets)
            feature.append(numeric)
    out=np.asarray(feature,dtype=np.float32)
    assert len(out)==len(records)
    return out

def train(split):
    if split=="main":
        with (HERE/"advanced_features.pkl").open("rb") as f:
            rows,parts,x,_=pickle.load(f)
        enrichment=relation.setup_feature_additions(rows,parts)
        x=[np.column_stack((u,z)) for u,z in zip(x,enrichment)]
    else:
        with (HERE/"semantic_holdout.pkl").open("rb") as f:
            rows,parts,x,*_=pickle.load(f)
    started=time.monotonic()
    extra=[features(r,p) for r,p in zip(rows,parts)]
    joint=[np.column_stack((old,meta)) for old,meta in zip(x,extra)]
    shallow=[np.column_stack((old[:,:44],meta)) for old,meta in zip(x,extra)]
    print(split,"new contextual features",extra[0].shape,round(time.monotonic()-started,1),flush=True)
    label=parts[0]['labels']
    vertical=np.array([r['vertical'] for r in rows[0]])[parts[0]['groups']]
    weighted=np.where(vertical=='Services',4.5,1.0)*np.where(label,1.16,1.0)
    common=dict(n_estimators=530,learning_rate=.032,num_leaves=28,min_child_samples=21,
                subsample=.86,subsample_freq=1,colsample_bytree=.78,reg_lambda=2.2,n_jobs=4,verbosity=-1)
    models=[
        (LGBMClassifier(**common,random_state=8),joint,weighted),
        (CatBoostClassifier(iterations=615,learning_rate=.071,depth=6,random_seed=738,
                            verbose=False,thread_count=4,allow_writing_files=False,l2_leaf_reg=4),
         joint,np.where(vertical=='Services',6.,1.)),
        (LGBMClassifier(**dict(common,num_leaves=15,n_estimators=390),random_state=119),shallow,
         np.where(vertical=='Services',4.,1.)),
    ]
    outputs=[]
    with threadpool_limits(limits=4):
        for i,(model,inputs,weights) in enumerate(models,1):
            t=time.monotonic()
            model.fit(inputs[0],label,sample_weight=weights)
            outputs.append([model.predict_proba(matrix)[:,1] for matrix in inputs[1:]])
            print(split,"specialist",i,round(time.monotonic()-t,1),flush=True)
    if split=="main":
        np.savez(HERE/"price_rescue_main.npz",val=np.stack([m[0] for m in outputs]),
                 test=np.stack([m[1] for m in outputs]))
    else:
        np.savez(HERE/"price_rescue_holdout.npz",holdout=np.stack([m[0] for m in outputs]))
