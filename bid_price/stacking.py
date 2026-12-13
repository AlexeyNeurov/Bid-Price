import os

import numpy as np

from sklearn.model_selection import StratifiedGroupKFold

from . import judge as judge

from . import learned_meta as m

os.environ["AVITO_JUDGE_BACKEND"]="cuda"

def grouped_fit(datasets,domain_weight,seed=451,evaluation=None,fold_predict=False):
    xs=[]; ys=[]; strata=[]; keys=[]; categories=[]; sources=[]; targets=[]
    for source,(rows,_,x,ids,names) in enumerate(datasets):
        xs.append(x)
        ys.extend(rows[i]["target"]==name for i,name in zip(ids,names))
        categories.extend(rows[i]["vertical"] for i in ids)
        strata.extend(f'{source}{rows[i]["vertical"]}{rows[i]["target"]!=judge.NONE}' for i in ids)
        keys.extend(rows[i]["chat_id"] for i in ids)
        sources.extend([source]*len(ids))
        targets.extend(rows[i]["target"]!=judge.NONE for i in ids)
    x=np.concatenate(xs)
    y=np.array(ys,dtype=np.int8)
    sources=np.array(sources)
    targets=np.array(targets)
    categories=np.array(categories)
    keys=np.array(keys,dtype=object)
    labels=np.array(strata,dtype=object)
    result=np.empty(len(y))
    cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed)
    splits=cv.split(x,labels,groups=keys) if evaluation is None or fold_predict else [(np.arange(len(y)),None)]
    external=[]
    for fit,hold in splits:
        sample=np.where(sources[fit]==0,domain_weight,1.).astype(float)
        for v in judge.VERTICALS:
            a=(categories[fit]==v)&(sources[fit]==0)
            b=(categories[fit]==v)&(sources[fit]==1)
            rate_v=np.clip(np.mean(targets[fit][a]),.03,.97)
            rate_h=np.clip(np.mean(targets[fit][b]),.03,.97)
            sample[b]*=np.where(targets[fit][b],rate_v/rate_h,(1-rate_v)/(1-rate_h))
        model=m.estimator().fit(x[fit],y[fit],logisticregression__sample_weight=sample)
        if evaluation is not None:
            external.append(model.predict_proba(evaluation)[:,1])
        else:
            result[hold]=model.predict_proba(x[hold])[:,1]
    if evaluation is not None:
        return np.mean(external,axis=0)
    return np.split(result,[len(xs[0])])
