import os

import pickle

import sys

import time

from pathlib import Path

import numpy as np

from sklearn.decomposition import PCA

from sklearn.linear_model import LogisticRegression

from sklearn.model_selection import GroupKFold, train_test_split

from sklearn.preprocessing import StandardScaler

from threadpoolctl import threadpool_limits

from .runtime import work_directory

HERE = work_directory()

REFERENCE=(.52,.36,.36,.30)

def independent_ids(rows):
    # Reserve entire chat IDs as a control, including any repeated IDs.
    id_stratum={}
    for r in rows:
        id_stratum.setdefault(r['chat_id'],r['vertical']+str(r['target']!='NONE'))
    keys=np.array(list(id_stratum))
    strata=np.array(list(id_stratum.values()))
    kept,held=train_test_split(keys,test_size=.18,stratify=strata,random_state=86942)
    held=set(held)
    train=[i for i,r in enumerate(rows) if r['chat_id'] not in held]
    test=[i for i,r in enumerate(rows) if r['chat_id'] in held]
    return np.array(train),np.array(test)

def prep_holdout(directory):
    from . import advanced as advanced
    from . import relation as relation
    from . import candidates as extractor
    original=[extractor.read_split(directory,s) for s in ('train','val','test')]
    keep,held=independent_ids(original[0])
    held_ids={original[0][i]['chat_id'] for i in held}
    clean_val=[idx for idx,r in enumerate(original[1]) if r['chat_id'] not in held_ids]
    fit_rows=[original[0][i] for i in keep]+[original[1][i] for i in clean_val]
    hold_rows=[original[0][i] for i in held]
    rows=[fit_rows,hold_rows]
    parts=[extractor.collect(rs,name) for rs,name in zip(rows,('new-control-train','new-control-holdout'))]
    sources=[advanced.extend(rs,data) for rs,data in zip(rows,parts)]
    local=extractor.train_sparse(parts[0],parts[1],parts[1],rows[0])[:2]
    extra=advanced.augment_sparse(rows,parts,sources)
    values=[np.column_stack((a,b)) for a,b in zip(local,extra)]
    features=[extractor.group_features(p,x) for p,x in zip(parts,values)]
    for p in parts:
        for key in ('words','chars','dense'):
            del p[key]
    context=relation.setup_feature_additions(rows,parts)
    combined=[np.column_stack((x,c)) for x,c in zip(features,context)]
    with threadpool_limits(limits=4):
        base=np.stack([m[0] for m in relation.fit_suite(features,rows,parts,'holdout baseline')])
        linked=np.stack([m[0] for m in relation.fit_suite(combined,rows,parts,'holdout relations')])
    with (HERE/'semantic_holdout.pkl').open('wb') as stream:
        pickle.dump((rows,parts,combined,base,linked,keep,held,clean_val),stream,protocol=5)
    print('Independent grouped holdout saved',len(hold_rows),flush=True)
