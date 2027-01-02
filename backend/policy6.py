"""Synthetic retention environment and six isolated, simulated clients."""
import json
import numpy as np
from pathlib import Path
import torch
from torch import nn
from copy import deepcopy
from sklearn.metrics import brier_score_loss,roc_auc_score
from sklearn.model_selection import train_test_split
import pandas as pd
from backend.train import design,DATA

torch.set_num_threads(1)
torch.manual_seed(62)
rng=np.random.default_rng(62)
# Three risk levels, three response segments, four budget states.
cost=np.array([0,1,3])
reward=np.array([0,2,8])
groups=np.array([[0,.025,.065],[0,.095,.08],[0,-.03,-.05]])


def transition(s,a,uniform):
    risk,kind,cash=s.T
    probability=np.clip(np.array([.035,.12,.26])[risk]-groups[kind,a],.005,.6)
    stay=uniform[:,0]>probability
    margin=stay*(16+kind*5)-reward[a]
    next_risk=np.clip(risk+(uniform[:,1]>.66).astype(int)-(uniform[:,1]<.27).astype(int)-(a==2).astype(int),0,2)
    return np.c_[next_risk,kind,cash-cost[a]],margin,stay


def features(s):
    return torch.tensor(np.c_[np.eye(3)[s[:,0]],np.eye(3)[s[:,1]],s[:,2]/3],dtype=torch.float32)


def train():
    states=np.array(list(np.ndindex(3,3,4)))
    s=states[rng.integers(len(states),size=40000)]
    a=(rng.random(len(s))[:,None]*(s[:,2,None]>=cost).sum(1)[:,None]).astype(int).flatten()
    nxt,r,alive=transition(s,a,rng.random((len(s),2)))
    x,z=features(s),features(nxt)
    q=nn.Sequential(nn.Linear(7,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU(),nn.Linear(32,3))
    target=deepcopy(q)
    optimizer=torch.optim.Adam(q.parameters(),lr=.005)
    mask=torch.tensor(nxt[:,2,None]<cost)
    for step in range(3600):
        ix=rng.integers(len(s),size=256)
        with torch.no_grad():
            future=target(z[ix]).masked_fill(mask[ix],-1e6).amax(1)
            y=torch.tensor(r[ix]/25,dtype=torch.float32)+.92*torch.tensor(alive[ix])*future
        loss=nn.functional.mse_loss(q(x[ix]).gather(1,torch.tensor(a[ix,None])).flatten(),y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step%60==0:
            target.load_state_dict(q.state_dict())
    actions=q(features(states)).detach().numpy()
    actions[states[:,2,None]<cost]=-np.inf
    policy=actions.argmax(1).reshape(3,3,4)
    counts=np.ones((3,3,3,2))
    np.add.at(counts,(s[:,0],s[:,1],a,alive.astype(int)),1)
    # Independent randomized single-step audit at full budget.
    test=np.c_[rng.integers(3,size=(18000,2)),np.full(18000,3)]
    logged=rng.integers(3,size=len(test))
    _,net,_=transition(test,logged,rng.random((len(test),2)))
    scores={}
    for name,rule in [("DQN",policy[tuple(test.T)]),("None",np.zeros(len(test),int)),("Risk",np.where(test[:,0]==2,2,0))]:
        ips=net*3*(logged==rule)
        scores[name]=[ips.mean(),1.96*ips.std(ddof=1)/np.sqrt(len(test))]
    return dict(policy=policy.tolist(),counts=counts.tolist(),ips=scores)


def fed():
    df=pd.read_csv(DATA)
    df.TotalCharges=pd.to_numeric(df.TotalCharges,errors="coerce")
    x=design(df,json.loads(Path("lib/model.json").read_bytes())["schema"])
    x=np.c_[np.clip(x,-3,3),np.ones(len(x))]
    y=df.Churn.eq("Yes").to_numpy(int)
    tr,te=train_test_split(np.arange(len(y)),test_size=.2,random_state=42,stratify=y)
    tr,_=train_test_split(tr,test_size=.25,random_state=42,stratify=y[tr])
    partitions=np.array_split(tr[np.argsort(df.tenure.to_numpy()[tr],kind="stable")],6)
    def predict(i,w):
        return 1/(1+np.exp(-x[i]@w))
    def fit(parts):
        w=np.zeros(x.shape[1])
        metrics=[]
        for _ in range(30):
            local=[]
            for i in parts:
                theta=w.copy()
                for step in range(3):
                    theta-=.18*x[i].T@(predict(i,theta)-y[i])/len(i)
                local.append(theta)
            w=np.average(local,axis=0,weights=list(map(len,parts)))
            p=predict(te,w)
            metrics.append([roc_auc_score(y[te],p),brier_score_loss(y[te],p)])
        return metrics
    return dict(tenure=np.histogram(df.tenure.to_numpy()[tr],bins=[0,13,25,37,49,61,73])[0].tolist(),federated=fit(partitions),central=fit([tr]),clients=[[len(i),int(y[i].sum())] for i in partitions])


if __name__=="__main__":
    Path("lib/policy6.json").write_text(json.dumps(dict(**train(),**fed()),allow_nan=False,indent=2)+"\n")
