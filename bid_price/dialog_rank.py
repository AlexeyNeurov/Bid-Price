import math

import pickle

import sys

import time

from collections import Counter

from pathlib import Path

import numpy as np

import torch

from torch import nn

from torch.nn import functional as F

from . import judge as judge

from .runtime import work_directory

HERE = work_directory()

NONE=judge.NONE

class Dialogs:
    def __init__(self,rows,part,prepare_target):
        self.items=[]
        self.number=len(rows)
        self.candidates=len(part["records"])
        for i,row in enumerate(rows):
            bounds=part["bounds"]
            indices=[j for j in range(bounds[i],bounds[i+1]) if judge.suitable(part["records"][j][0])]
            if not indices:
                continue
            texts=[part["records"][j][0] for j in indices]
            target=row.get("target",NONE)
            if prepare_target and target!=NONE and target not in texts:
                continue
            repeat=Counter(texts)
            occurrences=[math.log(repeat[text]) for text in texts]
            correct=[text==target for text in texts]
            category=judge.VERTICALS.index(row["vertical"])
            self.items.append((i,indices,occurrences,correct,target==NONE,category))
        self.lengths=np.array([len(row[1]) for row in self.items])

    def batches(self,x,size,rng=None):
        order=np.arange(len(self.items))
        if rng is None:
            order=order[np.argsort(self.lengths)]
            ranges=[order[start:start+size] for start in range(0,len(order),size)]
        else:
            rng.shuffle(order)
            ranges=[]
            for start in range(0,len(order),size*12):
                bucket=order[start:start+size*12]
                bucket=bucket[np.argsort(self.lengths[bucket])]
                ranges += [bucket[j:j+size] for j in range(0,len(bucket),size)]
            rng.shuffle(ranges)
        for group in ranges:
            count=len(group)
            width=int(self.lengths[group].max())
            index=np.zeros((count,width),dtype=np.int64)
            valid=np.zeros((count,width),dtype=bool)
            correct=np.zeros((count,width+1),dtype=bool)
            repeats=np.zeros((count,width),dtype=np.float32)
            category=np.zeros(count,dtype=np.int64)
            ids=[]
            for k,entry in enumerate(group):
                row,indices,duplicates,positive,none,vertical=self.items[entry]
                size=len(indices)
                index[k,:size]=indices
                valid[k,:size]=True
                repeats[k,:size]=duplicates
                correct[k,:size]=positive
                correct[k,-1]=none
                category[k]=vertical
                ids.append(row)
            yield (ids,index,valid,torch.from_numpy(x[index]),torch.from_numpy(valid),
                   torch.from_numpy(repeats),torch.from_numpy(correct),torch.from_numpy(category))

class DialogueRanker(nn.Module):
    def __init__(self,dimension,width,attention=True):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(dimension,width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Dropout(.16),
            nn.Linear(width,width),
            nn.LayerNorm(width),
            nn.GELU(),
        )
        self.attention=nn.MultiheadAttention(width,4,dropout=.12,batch_first=True) if attention else None
        self.compare_norm=nn.LayerNorm(width)
        self.span=nn.Sequential(nn.Linear(width*3,width),nn.GELU(),nn.Dropout(.16),nn.Linear(width,1))
        self.none=nn.Sequential(nn.Linear(width*2+5,width),nn.GELU(),nn.Dropout(.14),nn.Linear(width,1))

    def forward(self,x,valid,repeats,category):
        local=self.encode(x)
        if self.attention is not None:
            peers=self.attention(local,local,local,key_padding_mask=~valid,need_weights=False)[0]
            local=self.compare_norm(local+peers)
        length=valid.sum(dim=1,keepdim=True)
        avg=(valid[:,:,None]*local).sum(dim=1)/length
        best=local.masked_fill(~valid[:,:,None],-1e4).amax(dim=1)
        repeated_avg=avg[:,None,:].expand_as(local)
        repeated_best=best[:,None,:].expand_as(local)
        candidate=self.span(torch.cat((local,repeated_avg,local*repeated_best),dim=2)).squeeze(-1)
        candidate=(candidate-repeats).masked_fill(~valid,-1e4)
        onehot=F.one_hot(category,num_classes=4).float()
        decline=self.none(torch.cat((avg,best,onehot,torch.log1p(length)),dim=1))
        return torch.cat((candidate,decline),dim=1)

class FeatureScale:
    def __init__(self,first):
        candidate=np.sign(first)*np.log1p(np.abs(first))
        self.mean=candidate.mean(axis=0)
        self.sd=candidate.std(axis=0).clip(.05)

    def convert(self,x):
        z=(np.sign(x)*np.log1p(np.abs(x))-self.mean)/self.sd
        return np.ascontiguousarray(z.clip(-9.,9.),dtype=np.float32)

def predict(model,spec,x):
    model.eval()
    candidate=np.zeros(spec.candidates,dtype=np.float32)
    reject=np.ones(spec.number,dtype=np.float32)
    for ids,index,valid,features,mask,repeats,_,cat in spec.batches(x,180):
        p=torch.softmax(model(features,mask,repeats,cat),dim=1).numpy()
        candidate[index[valid]]=p[:,:-1][valid]
        reject[ids]=p[:,-1]
    return candidate,reject

def train_and_predict(rows,parts,features,label):
    started=time.monotonic()
    transform=FeatureScale(features[0])
    x=[transform.convert(y) for y in features]
    specs=[Dialogs(r,p,i==0) for i,(r,p) in enumerate(zip(rows,parts))]
    print(label,"dialogues with candidates",*[len(z.items) for z in specs],flush=True)
    accumulated=[[] for _ in x[1:]]
    for seed,width,attention in [(872,80,False),(3250,80,True),(1122,96,True)]:
        rng=np.random.default_rng(seed)
        torch.manual_seed(seed)
        net=DialogueRanker(x[0].shape[1],width,attention)
        optim=torch.optim.AdamW(net.parameters(),lr=.00125,weight_decay=.018)
        stop=17
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=stop,eta_min=.00023)
        for epoch in range(stop):
            net.train()
            running=[]
            for _,_,_,z,mask,repeats,target,v in specs[0].batches(x[0],128,rng):
                opt=net(z,mask,repeats,v)
                partition=torch.logsumexp(opt,dim=1)
                marginal=torch.logsumexp(opt.masked_fill(~target,-1e4),dim=1)
                price_value=torch.logsumexp(opt[:,:-1],dim=1)-opt[:,-1]
                target_set=(~target[:,-1]).float()
                price_loss=F.binary_cross_entropy_with_logits(price_value,target_set,reduction="none")
                case_weight=1.+.25*(v==2).float()+.33*(v==3).float()*target_set
                loss=((partition-marginal+.25*price_loss)*case_weight).mean()
                optim.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),2.0)
                optim.step()
                running.append(float(loss.detach()))
            scheduler.step()
            if epoch+1 in (8,13,17):
                print(label,seed,epoch+1,round(float(np.mean(running)),4),round(time.monotonic()-started,1),flush=True)
            if epoch+1 in (13,17):
                for i,(sp,z) in enumerate(zip(specs[1:],x[1:])):
                    accumulated[i].append(predict(net,sp,z))
    return [(np.mean([p for p,n in predictions],axis=0),np.mean([n for p,n in predictions],axis=0))
            for predictions in accumulated]

def fit(split):
    if split=="main":
        import relation
        with (HERE/"advanced_features.pkl").open("rb") as f:
            rows,parts,features,_=pickle.load(f)
        additions=relation.setup_feature_additions(rows,parts)
        merged=[np.column_stack((x,extra)) for x,extra in zip(features,additions)]
        del features,additions
        vals=train_and_predict(rows,parts,merged,"main")
        np.savez(HERE/"dialog_rank_scores.npz",val=vals[0][0],val_none=vals[0][1],
                 test=vals[1][0],test_none=vals[1][1])
    else:
        with (HERE/"semantic_holdout.pkl").open("rb") as f:
            rows,parts,features,*_=pickle.load(f)
        vals=train_and_predict(rows,parts,features,"holdout")
        np.savez(HERE/"dialog_rank_holdout.npz",holdout=vals[0][0],holdout_none=vals[0][1])
