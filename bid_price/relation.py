import math

import pickle

import re

import sys

import time

from collections import Counter

from pathlib import Path

import numpy as np

from catboost import CatBoostClassifier

from lightgbm import LGBMClassifier

from sklearn.model_selection import StratifiedKFold

from threadpoolctl import threadpool_limits

from . import advanced as advanced

from . import candidates as extractor

from .runtime import work_directory

HERE = work_directory()

NOPRICE = extractor.NONE

CURRENCY = re.compile(r'(?:[₽$€]|тыс(?:яч[аиу]?)?|рубл\w*|руб\.?|млн\.?|миллион\w*|лям\w*|[ркт]\.?)$', re.I)

SENTENCE = re.compile(r'[!?;\n]|(?<!\d)[.,](?!\d)')

MONEY_KEY = re.compile(r'\d+(?:[,.]\d+)*')

RANGE_BOUNDARY = re.compile(r'\s*(?:[-–—/]|до|или)\s*$',re.I)

MASKED = re.compile(r'\\u[0-9a-f]{4}|<[A-Z_0-9#:-]+>',re.I)

CUES = {
    'offer': r'\b(?:забер\w*|куп(?:лю|им|ила? бы|ить)|возьм\w*|взял[аи]? бы|берите|продад\w*|продашь|отдад\w*|уступ\w*|предлагаю|могу дать|готов\w* (?:дать|рассмотреть))\b',
    'price_agreement': r'\b(?:сойд[её]мся|договор\w*|по рукам|устро\w*|подходит|подойд\w*|согла\w*|беру|бер[её]м|устраива\w*)\b',
    'funds': r'\b(?:бюджет\w*|максимум|потолок|рассчитыва\w*|на руках|по деньгам|хват\w*|(?:у|есть у)\s+(?:меня|нас)|выше не могу|с собой|улож\w*|накоп\w*|не больше|не более)\b',
    'seller_price': r'\b(?:стоит|стоимость|ваша цена|вы просите|изначальная цена|предлагаете|за сколько|сколько стоит|какая цена|цена такая|вы говорили)\b',
    'decline': r'\b(?:дорого|дороговато|не готов\w*|не соглас\w*|не подходит|не устраива\w*|не потяну|не вариант|не куплю|не буду)\b',
    'completed': r'\b(?:продан\w*|уехал\w*|уже (?:куп\w*|наш\w*|заказ\w*|взя\w*|прода\w*|наш[её]л)|раньше брал\w*|заказали уж\w*)\b',
    'comparison': r'\b(?:наш[её]л|нашла|нашли|в другом месте|другой вариант|в другом объявлении|предложили|предлагают|предлагали|брал|покупал|дешевле|по рынку|у других)\b',
    'ancillary': r'\b(?:допла\w*|сверху|стоимость доставки|за доставку|за пересыл\w*|добав\w*|дополнительно|комисси\w*|залог\w*|ремонт\w*|коммунал\w*|восстанов\w*|за дорогу|замен[уа]\w*)\b',
    'extra_cost': r'\b(?:обмен\w*|без (?:расход\w*|достав\w*|запчаст\w*)|с доплатой|скидк\w*|цену сниз\w*|уступите на|скинете на)\b',
    'reverse': r'\b(?:выкуп\w*|скуп\w*|отдам|продам|возьм[её]те|вы бер[её]те|вы покупа\w*|взяли бы|мне за него|за мой)\b',
    'service_unit': r'\b(?:за (?:миссию|час|сутки|день|метр|квадрат|куб|штуку|месяц|слайд|карточк\w*|работу|человека)|(?:в|на) (?:час|сутки|месяц)|ежемесячно|за кв\.?)\b',
    'correction': r'\b(?:ошиб(?:ся|лась|лись)|опечатк\w*|имел\w* в виду|точнее|перепутал\w*|исправляюсь|хотел\w* сказать|правильнее|оговорил\w*)\b',
    'clarification': r'\b(?:правильно понял\w*|это за|за какую|то есть|верно|правильно|так же|окончательная цена|так получается|в какую сумму)\b',
    'response_reject': r'\b(?:не отдам|нет|мало|ниже не|не уступлю|не смогу|не интересно|не интересует|не готов|не продам)\b',
    'response_accept': r'\b(?:да|хорошо|договорились|согласен|согласна|подходит|приезжайте|забирайте|по рукам|оформляйте|готов)\b',
}

CUES = {key: re.compile(value,re.I) for key,value in CUES.items()}

TRANSACTION = [
    re.compile(pattern, re.I) for pattern in (
    r'\b(?:за|до|примерно|около|на|по)\s*$', r'\b(?:скид\w*|доплат\w*|ремонт\w*|залог\w*)\s+(?:на|за|в)?\s*$',
    r'^\s*[-, .]*(?:не интересно|дорого|не устро\w*|не готов\w*|не подойд\w*|не рассматрива\w*)\b',
    r'\b(?:мог\w*|готов\w*|есть|возьм\w*|беру|предлагаю|потяну)\s*(?:например|примерно|только|сразу|за|до)?\s*$',
    r'^\s*[-, .]*(?:хват\w*|устро\w*|сойд[её]мся|договор\w*|готов\w*|реально|к примеру|думаю)\b',
    r'^\s*[-, .]*(?:сверху|за достав\w*|бензин|комисс\w*|допла\w*)\b',
    r'\b(?:до|от)\s+[\d ,.]+\s+(?:до|и)\s*$',
    r'\b(?:продал[аи]?|уже|продан[ао]?|отдал[аи]?|ушл[аои])\s*(?:сегодня|вчера|за|по)?\s*$',
    r'^\s*[-, .]*(?:в месяц|за сутки|в день|за час|за метр|за квадрат|за работу|за штуку|за человека)\b',
    r'^\s*[-, .]*(?:не больше|больше нет|потолок|максимум|край)\b',
    r'\b(?:максимум|потолок|бюджет|край|выше|дешевле|максимальная)(?:\s+это)?(?:\s+до)?\s*[:=]?\s*$',
    r'\b(?:пере[дп]утал\w*|ошиб\w*|точнее|хотел\w*(?: сказать)?|имел\w* в виду|опечат\w*)\s*[:,]?\s*$',
)]

def candidate_numbers(fragment):
    return tuple(re.sub(r'\D','',m[0]).lstrip('0') for m in MONEY_KEY.finditer(fragment))

def closeness(first,second):
    return abs(math.log1p(first)-math.log1p(second))

def relation_matrix(rows,data):
    extra = []
    for i,r in enumerate(rows):
        lo,hi = data['bounds'][i:i+2]
        group = data['records'][lo:hi]
        if not group:
            continue
        category=r['vertical']
        messages=[(m['side'] is True,MASKED.sub(lambda match:' '*len(match[0]),m.get('text') or ''))
                  for m in r['messages']]
        seller_amounts=[]
        for j,(side,message) in enumerate(messages):
            if side:
                for a,b in extractor.candidate_spans(message):
                    fragment=message[a:b]
                    if not MONEY_KEY.search(fragment) and not CURRENCY.search(fragment):
                        continue
                    value,scale=extractor.price_value(fragment,category)
                    seller_amounts.append((fragment,j,value*scale,candidate_numbers(fragment)))
        buyer_amounts=[(fragment,j,a,b,price,candidate_numbers(fragment))
                       for fragment,j,a,b,price in group]
        last_seller = ''
        before = []
        for side,msg in messages:
            before.append(last_seller)
            if side and msg.strip():
                last_seller=msg
        following = [''] * len(messages)
        following_seller = ''
        for j in range(len(messages)-1,-1,-1):
            side,msg=messages[j]
            following[j]=following_seller
            if side and msg.strip():
                following_seller=msg
        later_correction = [j for j,(side,msg) in enumerate(messages) if not side and CUES['correction'].search(msg)]
        previously_rejected = [j for j,(side,msg) in enumerate(messages) if not side and CUES['decline'].search(msg)]
        for fragment,j,a,b,price,key in buyer_amounts:
            message=messages[j][1]
            left,right=message[:a],message[b:]
            l_clause=SENTENCE.split(left)[-1][-100:]
            r_clause=SENTENCE.split(right)[0][:100]
            local=l_clause+' MOUNT '+r_clause
            both=left[-40:]+' MOUNT '+right[:40]
            prev,after=before[j],following[j]
            same_turn=[item for item in buyer_amounts if item[1]==j and item[2]!=a]
            related_other=[item for item in buyer_amounts if item[1]!=j and
                           (item[4]==price or key and item[5]==key)]
            same_place=[item for item in buyer_amounts if item[1]==j and item[2]==a and item[3]!=b]
            previous_offer=[item for item in buyer_amounts if item[1]<j and item[4]>0]
            following_offer=[item for item in buyer_amounts if item[1]>j and item[4]>0]
            past_seller=[(seller_price,turn) for _,turn,seller_price,_ in seller_amounts if turn<j]
            later_seller=[(seller_price,turn) for _,turn,seller_price,_ in seller_amounts if turn>j]
            pos_context=any(CUES[k].search(local) for k in ('offer','funds','price_agreement'))
            neg_context=any(CUES[k].search(local) for k in ('decline','completed','ancillary','extra_cost'))
            local_keys={item[5] for item in same_turn if item[5]}
            prev_clauses=SENTENCE.split(prev)
            after_clauses=SENTENCE.split(after)
            group_scores=[
                len(related_other),len({item[1] for item in related_other}),len(seller_amounts),
                sum(item[4]==price for item in related_other),sum(item[5]==key for item in related_other),
                max((len(item[0]) for item in related_other),default=0),
                sum(item[1]<j for item in related_other),sum(item[1]>j for item in related_other),
                sum(bool(CURRENCY.search(item[0])) for item in related_other),
                sum(num==key for _,turn,_,num in seller_amounts if turn<j and key),
                sum(num==key for _,turn,_,num in seller_amounts if turn>j and key),
                sum(val==price for _,_,val,_ in seller_amounts if val>0),
                min((closeness(val,price) for val,_ in past_seller),default=100),
                min((closeness(val,price) for val,_ in later_seller),default=100),
                min((closeness(item[4],price) for item in previous_offer),default=100),
                min((closeness(item[4],price) for item in following_offer),default=100),
                len(same_place),len(local_keys),sum(item[4]>price for item in same_turn),
                sum(item[4]<price for item in same_turn),len(prev_clauses),len(after_clauses),len(fragment),
                len(l_clause),len(r_clause),len(local),len(left.rstrip()),len(right.lstrip()),
                bool(key and key in local_keys),bool(CURRENCY.search(fragment)),bool(CURRENCY.search(right[:12])),
                len(later_correction),sum(k>j for k in later_correction),sum(k>j for k in previously_rejected),
                bool(RANGE_BOUNDARY.search(left)),bool(re.match(r'\s*(?:[-—–]|до|или)\s*\d',right,re.I)),
                '?' in local, '?' in prev,'?' in after,
                pos_context,neg_context,pos_context and neg_context,
            ]
            extra.append([
                *group_scores,
                *[bool(p.search(v)) for p,v in zip(TRANSACTION, (left,left,r_clause,left,r_clause,r_clause,left,left,
                                                                 r_clause,r_clause,left,left))],
                *[bool(pattern.search(t)) for pattern in CUES.values()
                  for t in (l_clause,r_clause,both, prev[:260],after[:260])],
            ])
    matrix=np.asarray(extra,dtype=np.float32)
    assert len(matrix)==len(data['records'])
    return matrix

def setup_feature_additions(rows,parts):
    out=[]
    for group,data in zip(rows,parts):
        t=time.monotonic()
        out.append(relation_matrix(group,data))
        print('Relation features',len(group),out[-1].shape,round(time.monotonic()-t,1),flush=True)
    return out

def model_suite():
    common=dict(n_estimators=550, learning_rate=.031, num_leaves=28,min_child_samples=25,
                subsample=.85,subsample_freq=1,colsample_bytree=.78,reg_lambda=2,n_jobs=4,verbosity=-1)
    return [
        (LGBMClassifier(**common,random_state=402), 1.0),
        (LGBMClassifier(**dict(common,num_leaves=18,n_estimators=600),random_state=18), 2.2),
        (CatBoostClassifier(iterations=670,learning_rate=.067,depth=6,random_seed=803,
                            verbose=False,thread_count=4,allow_writing_files=False,l2_leaf_reg=4), 1.0),
    ]

def sample_weights(rows,data,multiplier):
    if multiplier==1.0:
        return None
    vertical = np.array([r['vertical'] for r in rows])[data['groups']]
    return np.where(vertical=='Services',multiplier,1.0)

def fit_suite(features, rows, parts, mode):
    predictions=[]
    for i,(model,multiplier) in enumerate(model_suite()):
        now=time.monotonic()
        model.fit(features[0],parts[0]['labels'],sample_weight=sample_weights(rows[0],parts[0],multiplier))
        predictions.append([model.predict_proba(m)[:,1] for m in features[1:]])
        print(mode,i+1,round(time.monotonic()-now,1),flush=True)
        if len(parts)==3:
            advanced.score_report(rows[1],parts[1],predictions[-1][0])
    return predictions

def local_experiment():
    with (HERE/'advanced_features.pkl').open('rb') as stream:
        rows,parts,features,text=pickle.load(stream)
    additions=setup_feature_additions(rows,parts)
    enriched=[np.column_stack((x,addition)) for x,addition in zip(features,additions)]
    with threadpool_limits(limits=4):
        observed=fit_suite(enriched,rows,parts,'relational')
    np.savez(HERE/'relation_scores.npz',val_probs=np.stack([m[0] for m in observed]),
             test_probs=np.stack([m[1] for m in observed]))

def refit(directory):
    rows = [extractor.read_split(directory, stem) for stem in ('train','val','test')]
    full_rows,test_rows=rows[0]+rows[1],rows[2]
    full=extractor.collect(full_rows,'combined')
    test=extractor.collect(test_rows,'test')
    full_src,test_src=advanced.extend(full_rows,full),advanced.extend(test_rows,test)
    standard=extractor.train_sparse(full,test,test,full_rows)[:2]
    extended=advanced.augment_sparse([full_rows,test_rows],[full,test],[full_src,test_src])
    txt=[np.column_stack((x,y)) for x,y in zip(standard,extended)]
    rows,parts=[full_rows,test_rows],[full,test]
    features=[extractor.group_features(p,s) for p,s in zip(parts,txt)]
    additional=setup_feature_additions(rows,parts)
    enriched=[np.column_stack((x,add)) for x,add in zip(features,additional)]
    with threadpool_limits(limits=4):
        base=np.stack([m[0] for m in fit_suite(features,rows,parts,'refit v2')])
        np.savez(HERE/'refit_scores.npz',base=base)
        relation=np.stack([m[0] for m in fit_suite(enriched,rows,parts,'refit plus relations')])
    np.savez(HERE/'refit_scores.npz',base=base,relation=relation)
