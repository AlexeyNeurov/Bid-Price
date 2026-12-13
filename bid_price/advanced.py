import os

import pickle

import re

import sys

import time

from pathlib import Path

import numpy as np

from catboost import CatBoostClassifier

from lightgbm import LGBMClassifier, LGBMRanker

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from sklearn.linear_model import LogisticRegression

from sklearn.model_selection import GroupKFold

from threadpoolctl import threadpool_limits

from . import candidates as extractor

from .span_filter import suitable

from .runtime import work_directory

HERE = work_directory()

NEAR = (
    r'\b(?:оформл\w*|согла\w*|подходит|сойдемся|сойдёмся|подумаю|устраива\w*|по рукам|договорились)\b',
    r'\b(?:не готов\w*|не согла\w*|не устраива\w*|не подойдет|для меня|не по карману|дороговато|дорого)\b',
    r'\b(?:не могу|нет столько|не хват\w*|к сожалению|всего|только|средств|зарплат\w*)\b',
    r'\b(?:авито|достав\w*|курьер\w*|самовывоз\w*|комис\w*|бензин|расход\w*|путь|дорогу)\b',
    r'\b(?:не куп\w*|отказ\w*|передум\w*|уже куп\w*|уже наш\w*|уже взял\w*|уже прод\w*)\b',
    r'\b(?:в друг\w*|другие|там|нашел|нашёл|нашла|нашли|предлагали|предложили|купил|взял|брал|продал|цена рынка)\b',
    r'\b(?:выкуп\w*|скуп\w*|сдать|обмен\w*|доплат\w*|в наличии|оцен\w*|на продажу)\b',
    r'\b(?:рубл\w*|тысяч\w*|тыс|миллион\w*|млн|₽|тр|налич\w*|цен\w*|бюджет\w*)\b',
    r'\b(?:см|мм|м2|мин|метр\w*|штук\w*|адрес|процент\w*|этаж\w*|год\w*|пробег\w*)\b',
    r'\b(?:несколько|оба|все|всё|за все|за всё|вместе|отдельно|каждый|за один|за одну|один)\b',
    r'\b(?:за|до|в пределах|на|максимум|потолок|край|предлагаю|могу|готов\w*)\s*$',
    r'^\s*(?:забер\w*|устро\w*|отдад\w*|отдам|возьм\w*|взял|куп\w*|рассмотр\w*|интерес\w*|можно|да|нет)\b',
    r'\b(?:получится|сможем|можете|можем|сможете|можно|вариант|уступите|дадим|согласны)\b',
    r'\b(?:за час|за сутки|в месяц|аренд\w*|за день|в день|за квадрат|за работу|за метр|за человека|под ключ|без ндс|с ндс)\b',
    r'\b(?:кажется|думал\w*|рассчитыва\w*|уступ\w*|берете|берёте|возьмете|возьмёте|ищу|возьмусь)\b',
)

NEAR = tuple(re.compile(x,re.I) for x in NEAR)

END_CLAUSE = re.compile(r'(?<!\d)[.,!?;](?!\d)|\n')

GREET = re.compile(r'^(?:\s*(?:здравствуйте|здравствуй|приветствую|привет|добрый день|доброе утро|добрый вечер|доброго времени суток)[!\s,.]*)+', re.I)

SHORT_MONEY = re.compile(r'(?i)^(?:\s*(?:за|по|до|от|на|а|ну)\b)?[\s:]*\d[0-9 ,.\u00a0]*(?:к|тр|т|₽|руб\.?|р|тыс\.?|тысяч|млн\.?)?[ \t!?.,)]*$')

def stamped_tokens(text, prefix):
    terms = extractor.tokens(text)
    features = []
    for n in (1, 2):
        features.extend(prefix + '_'.join(terms[i:i+n]) for i in range(len(terms)-n+1))
    return features

def extend(rows, data):
    extras, dialog_words, dialog_chars, local_labels, role_features = [], [], [], [], []
    for i, row in enumerate(rows):
        entries = [(bool(m['side']),m.get('text') or '') for m in row['messages']]
        by_side = {side: [text for current, text in entries if side == current] for side in (False,True)}
        context_words = ['category=' + row['vertical']]
        context_chars = []
        for j, (side, message) in enumerate(entries):
            clean = GREET.sub('', message)[:350]
            role = 's:' if side else 'b:'
            context_words += stamped_tokens(clean, role)
            if '?' in message:
                context_words += stamped_tokens(clean[:130], role+'ask_')
            if extractor.NUMBER.search(extractor.TAG.sub('', clean)):
                context_words += stamped_tokens(clean[:180], role+'num_')
                context_chars.append(role + extractor.normalized(clean[:150]))
            if j < 3 or j >= len(entries)-2:
                context_words += stamped_tokens(clean[:160],role+'edge_')
        dialog_words.append(' '.join(context_words))
        dialog_chars.append(' '.join(context_chars)[:1600])
        lo, hi = data['bounds'][i:i+2]
        group = data['records'][lo:hi]
        if not group:
            continue
        seller_numbers = []
        buyers_having_num = set(r[1] for r in group)
        for j, (side, text) in enumerate(entries):
            if side:
                for m in extractor.NUMBER.finditer(extractor.TAG.sub('',text)):
                    value, scale = extractor.price_value(text, row['vertical']) if m.start() == 0 else extractor.price_value(m[0], row['vertical'])
                    seller_numbers.append((j, m[0], value*scale))
        seller_joined = ' '.join(by_side[True])
        buyer_joined = ' '.join(by_side[False])
        case_features = ['category=' + row['vertical']]
        case_matches = [bool(pattern.search(seller_joined)) for pattern in NEAR]
        buyer_matches = [bool(pattern.search(buyer_joined)) for pattern in NEAR]
        amount_max = max(r[-1] for r in group)
        for fragment, j, start, end, amount in group:
            message = entries[j][1]
            me = GREET.sub('',message)
            left, right = message[:start], message[end:]
            left_clause = END_CLAUSE.split(left)[-1][-160:]
            right_clause = END_CLAUSE.split(right)[0][:160]
            before = ' '.join(text for _,text in entries[max(0,j-2):j])
            after = ' '.join(text for _,text in entries[j+1:j+3])
            reply_str = ' '.join(text for side,text in entries[j+1:j+3] if side)
            repeated = [past-j for past,text,val in seller_numbers if text == fragment]
            equal_value = [past-j for past,text,val in seller_numbers if val == amount and val > 0]
            prev_seller = next((text for side,text in reversed(entries[:j]) if side),'')
            numbers_later = sorted({turn for _,turn,_,_,_ in group if turn > j})
            extras.append([
                len(by_side[False]),len(by_side[True]),len(seller_numbers),len(buyers_having_num),
                len(seller_joined),len(buyer_joined),len(numbers_later),
                message == by_side[False][0], message == by_side[False][-1],
                bool(SHORT_MONEY.match(me)),len(me),len(left_clause),len(right_clause),
                len(repeated),len(equal_value),len([p for p in repeated if p < 0]),
                len([p for p in repeated if p > 0]),len([p for p in equal_value if p < 0]),
                min((abs(p) for p in repeated),default=100), min((abs(p) for p in equal_value), default=100),
                len({m[0] for m in group}),amount == amount_max,
                amount >= 10000 and row['vertical'] == 'Services',
                bool(extractor.NUMBER.search(prev_seller)),bool(extractor.NUMBER.search(reply_str)),
                '?' in prev_seller,'?' in reply_str,
                *case_matches,*buyer_matches,
                *[bool(p.search(t)) for p in NEAR for t in (left_clause,right_clause,before,after,me)],
            ])
            left_word = stamped_tokens(left_clause[-85:],'l_')
            right_word = stamped_tokens(right_clause[:85],'r_')
            near_word = stamped_tokens(left[-32:] + ' anchor ' + right[:36],'x_')
            other_word = stamped_tokens(before[:120],'b_') + stamped_tokens(after[:130],'a_')
            role_features.append(' '.join(case_features + left_word + right_word + near_word + other_word))
            context_candidate = ' '.join((extractor.normalized(left[-32:]), 'Ñ[' + fragment.lower() + ']Ñ',
                                          extractor.normalized(right[:40])))
            local_labels.append(context_candidate)
    if len(extras) != len(data['records']):
        raise RuntimeError('Candidate features are misaligned')
    data['dense'] = np.column_stack((data['dense'], np.asarray(extras,dtype=np.float32)))
    return dialog_words, dialog_chars, role_features, local_labels

def binary_fit(x, y, x_others, folds, c, *, balanced=None):
    results = [np.zeros(matrix.shape[0],dtype=np.float32) for matrix in (x,*x_others)]
    for fit, hold in folds:
        model = LogisticRegression(solver='liblinear',C=c,class_weight=balanced,max_iter=150)
        model.fit(x[fit],y[fit])
        results[0][hold] = model.decision_function(x[hold])
        for i, matrix in enumerate(x_others,1):
            results[i] += model.decision_function(matrix) / len(folds)
    return results

def augment_sparse(rows, sets, sources):
    start_time = time.monotonic()
    keys = np.array([row['chat_id'] for row in rows[0]])
    dialog_folds = list(GroupKFold(n_splits=5,shuffle=True,random_state=2026).split(keys,groups=keys))
    local_folds = list(GroupKFold(n_splits=5,shuffle=True,random_state=2026).split(
        sets[0]['labels'],groups=keys[sets[0]['groups']]))
    added_scores = [[] for _ in sets]
    for i, vectorizer in enumerate([
        CountVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False,min_df=3,binary=True,dtype=np.float32),
        TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=6,max_features=145000,dtype=np.float32),
        CountVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False,min_df=3,binary=True,dtype=np.float32),
        TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=4,max_features=150000,dtype=np.float32),
    ]):
        dia = i < 2
        folds = dialog_folds if dia else local_folds
        y = (np.array([r['target'] != extractor.NONE for r in rows[0]], dtype=np.int8)
             if dia else sets[0]['labels'])
        matrices = [vectorizer.fit_transform(sources[0][i]), *[vectorizer.transform(s[i]) for s in sources[1:]]]
        coefficients = binary_fit(matrices[0],y,matrices[1:],folds,[0.15,7.0,0.22,8.0][i])
        for part, score, blocks in zip(sets,coefficients,added_scores):
            blocks.append(score[part['groups']] if dia else score)
        print(f'Additional text model {i+1}/4 in {time.monotonic()-start_time:.1f}s',flush=True)
    return [np.column_stack(matrix) for matrix in added_scores]

def ranks_input(data, feats, text_scores, rows):
    extra_rows, target, group_sizes, original = [], [], [], []
    for i,(start,stop) in enumerate(zip(data['bounds'],data['bounds'][1:])):
        if stop == start:
            continue
        group = feats[start:stop]
        scores = text_scores[start:stop]
        extras = np.stack([scores.max(axis=0), scores.mean(axis=0)]).flatten()
        for j in range(start,stop):
            original.append(j)
            extra_rows.append(np.r_[feats[j],extras,False])
        original.append(-1)
        none_features = np.full(feats.shape[1],-1,dtype=np.float32)
        none_features[:4] = group[0,:4]
        extra_rows.append(np.r_[none_features,extras,True])
        target.extend(data['labels'][start:stop])
        target.append(rows[i].get('target',extractor.NONE) == extractor.NONE)
        group_sizes.append(stop-start+1)
    return np.asarray(extra_rows,dtype=np.float32),np.asarray(target),group_sizes,np.asarray(original)

def score_report(rows, data, probs):
    preds = []
    for start,stop in zip(data['bounds'],data['bounds'][1:]):
        if start == stop:
            preds.append((extractor.NONE,0.0))
            continue
        choices = [(data['records'][j][0],probs[j]) for j in range(start,stop) if suitable(data['records'][j][0])]
        preds.append(max(choices,key=lambda p:p[1],default=(extractor.NONE,0.0)))
    for threshold in (.34,.46,.56):
        extractor.report(rows,preds,dict.fromkeys(extractor.VERTICALS,threshold))

def build_features(directory):
    rows = [extractor.read_split(directory, stem) for stem in ('train','val','test')]
    parts = [extractor.collect(r,stem) for r,stem in zip(rows,('train','val','test'))]
    sources = [extend(r,d) for r,d in zip(rows,parts)]
    local_scores = extractor.train_sparse(*parts,rows[0])
    extra_scores = augment_sparse(rows,parts,sources)
    text_scores = [np.column_stack((local,extra)) for local,extra in zip(local_scores,extra_scores)]
    features = [extractor.group_features(data,score) for data,score in zip(parts,text_scores)]
    for part in parts:
        for key in ('words','chars','dense'):
            del part[key]
    return rows,parts,features,text_scores

def train(directory):
    cache = HERE/'advanced_features.pkl'
    if cache.exists():
        with cache.open('rb') as source:
            rows,parts,features,text_scores=pickle.load(source)
    else:
        rows,parts,features,text_scores=build_features(directory)
        with cache.open('wb') as out:
            pickle.dump((rows,parts,features,text_scores),out,protocol=5)
    predictions = []
    y = parts[0]['labels']
    vertical = np.array([r['vertical'] for r in rows[0]])[parts[0]['groups']]
    with threadpool_limits(limits=5):
        common=dict(n_estimators=550, learning_rate=.031, num_leaves=28,
                    min_child_samples=25, subsample=.85, subsample_freq=1,
                    colsample_bytree=.78, reg_lambda=2, n_jobs=5, verbosity=-1)
        for name,model,weights in [
            ('light', LGBMClassifier(**common,random_state=402), None),
            ('light_weighted', LGBMClassifier(**dict(common,num_leaves=18,n_estimators=600),random_state=18),
             np.where(vertical=='Services',2.2,1.0)),
            ('cat',CatBoostClassifier(iterations=670,learning_rate=.067,depth=6,random_seed=803,
                    verbose=False,thread_count=5,allow_writing_files=False,l2_leaf_reg=4), None),
        ]:
            started=time.monotonic()
            model.fit(features[0], y, sample_weight=weights)
            pv,pt=[model.predict_proba(matrix)[:,1] for matrix in features[1:]]
            predictions.append((pv,pt))
            print(name,round(time.monotonic()-started,1),flush=True)
            score_report(rows[1],parts[1],pv)
            save_scores(predictions)
        ranked = [ranks_input(data,feat,txt,r) for data,feat,txt,r in zip(parts,features,text_scores,rows)]
        xa, target, groups, _ = ranked[0]
        ranker=LGBMRanker(**dict(common,n_estimators=430,learning_rate=.032,num_leaves=22),
                         random_state=319,objective='lambdarank',lambdarank_truncation_level=4)
        ranker.fit(xa,target,group=groups)
        rank_probs=[]
        for (x,_,gs,original), data in zip(ranked[1:],parts[1:]):
            scores=ranker.predict(x)
            got=np.zeros(len(data['records']),dtype=np.float32)
            offset=0
            for n in gs:
                eq=scores[offset:offset+n] - np.max(scores[offset:offset+n])
                e=np.exp(eq * .85)
                got[original[offset:offset+n-1]]=e[:-1]/e.sum()
                offset+=n
            rank_probs.append(got)
        predictions.append(rank_probs)
        print('ranker',flush=True)
        score_report(rows[1],parts[1],rank_probs[0])
        save_scores(predictions)

def save_scores(predictions):
    np.savez(HERE/'advanced_scores.npz',val_probs=np.stack([m[0] for m in predictions]),
             test_probs=np.stack([m[1] for m in predictions]))
