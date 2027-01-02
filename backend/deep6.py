"""CPU benchmark. Only aggregate research results leave this process."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,brier_score_loss,average_precision_score
from threadpoolctl import threadpool_limits
from backend.train import design,DATA

torch.set_num_threads(2)
torch.manual_seed(26)
rng=np.random.default_rng(26)


class Tokens(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.w=nn.Parameter(torch.randn(d,16)*.15)
        self.b=nn.Parameter(torch.randn(d,16)*.15)
        self.cls=nn.Parameter(torch.zeros(1,1,16))
        self.body=nn.TransformerEncoderLayer(16,4,48,.1,batch_first=True)
        self.out=nn.Linear(16,1)

    def forward(self,x):
        h=x.unsqueeze(-1)*self.w+self.b
        return self.out(self.body(torch.cat([self.cls.expand(len(x),1,16),h],1))[:,0])


class Additive(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.features=nn.Conv1d(d,d*8,1,groups=d)
        self.head=nn.Linear(d*8,1)

    def forward(self,x):
        return self.head(torch.tanh(self.features(x.unsqueeze(-1))).squeeze(-1))


class Graph(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.project=nn.Linear(d,16)
        self.out=nn.Sequential(nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))

    def forward(self,x):
        h=torch.relu(self.project(x))
        return self.out(torch.cat([h[:,0],h[:,1:].mean(1)],1))


def run():
    df=pd.read_csv(DATA)
    df.TotalCharges=pd.to_numeric(df.TotalCharges,errors="coerce")
    y=df.Churn.eq("Yes").to_numpy(int)
    tr,te=train_test_split(np.arange(len(y)),test_size=.2,random_state=42,stratify=y)
    tr,va=train_test_split(tr,test_size=.25,random_state=42,stratify=y[tr])
    x=design(df,json.loads(Path("lib/model.json").read_bytes())["schema"]).astype("float32")
    test,valid=y[te],y[va]
    record={}
    def add(name,v,p,params):
        group=df.SeniorCitizen.to_numpy()[te]
        err=max(abs(np.mean((test-p)[group==i])) for i in (0,1))
        record[name]=dict(auc=float(roc_auc_score(test,p)),ap=float(average_precision_score(test,p)),
                          brier=float(brier_score_loss(test,p)),ageGap=float(err),parameters=int(params))
        preds.append((v,p))
        print(name,record[name],flush=True)
    preds=[]
    logistic=LogisticRegression(max_iter=1500).fit(x[tr],y[tr])
    def prob(a):
        return logistic.predict_proba(a)[:,1]
    add("Logistic",prob(x[va]),prob(x[te]),x.shape[1]+1)
    d=x.shape[1]
    idx=NearestNeighbors(n_neighbors=7).fit(x[tr]).kneighbors(x,return_distance=False)
    neighbors=tr[idx]
    for i in tr:
        neighbors[i]=np.r_[neighbors[i][neighbors[i]!=i][:6],i]
    extended=np.concatenate([x[:,None],x[neighbors[:,:6]]],axis=1)
    for name,model in [("Neural additive",Additive(d)),("GraphSAGE",Graph(d)),("FT-Transformer",Tokens(d))]:
        a=torch.from_numpy(extended if name=="GraphSAGE" else x)
        b=torch.tensor(y,dtype=torch.float32)
        optim=torch.optim.AdamW(model.parameters(),lr=.004)
        for _ in range(16):
            for batch in np.array_split(rng.permutation(tr),24):
                optim.zero_grad()
                loss=nn.functional.binary_cross_entropy_with_logits(model(a[batch]).flatten(),b[batch])
                loss.backward()
                optim.step()
        model.eval()
        with torch.no_grad():
            p=torch.cat([model(chunk) for chunk in a.split(256)]).sigmoid().flatten().numpy()
        add(name,p[va],p[te],sum(k.numel() for k in model.parameters()))
    tab=TabNetClassifier(n_d=8,n_a=8,n_steps=3,seed=26,device_name="cpu",verbose=0)
    tab.fit(x[tr],y[tr],max_epochs=28,patience=0,batch_size=256,virtual_batch_size=64)
    add("TabNet",tab.predict_proba(x[va])[:,1],tab.predict_proba(x[te])[:,1],sum(k.numel() for k in tab.network.parameters()))
    a,b=[np.column_stack(m) for m in zip(*preds)]
    stack=LogisticRegression().fit(a,valid)
    add("Stack",stack.predict_proba(a)[:,1],stack.predict_proba(b)[:,1],sum(m["parameters"] for m in record.values())+6)
    v,p=preds[0]
    cal=np.sort(np.where(valid,1-v,v))
    sets=[]
    for level in range(80,100):
        q=cal[int(np.ceil((len(cal)+1)*level/100))-1]
        n=(p<=q).astype(int)+(1-p<=q).astype(int)
        sets.append(dict(level=level,q=float(q),coverage=np.mean(np.where(test,1-p,p)<=q),
                         both=int((n==2).sum()),empty=int((n==0).sum())))
    # Laplace approximation with a unit Gaussian prior on slopes.
    z=np.c_[x[tr],np.ones(len(tr))]
    w=prob(x[tr])
    h=z.T@(z*(w*(1-w))[:,None])+np.diag([1.]*d+[0.])
    coef=np.r_[logistic.coef_.ravel(),logistic.intercept_]
    samples=rng.multivariate_normal(coef,np.linalg.inv(h),size=400)
    probits=1/(1+np.exp(-np.c_[x[te],np.ones(len(te))]@samples.T))
    low,high=np.quantile(probits,[.025,.975],axis=1)
    stress=[]
    for amount in [0,.05,.1,.2,.4,.6,.8,1.]:
        values=x[te].copy()
        mask=rng.random(values[:,:3].shape)<amount
        values[:,:3][mask]=0
        # Worst signed perturbation for the bounded standardized numeric inputs.
        adv=x[te].copy()
        adv[:,:3]+=amount*np.sign(coef[:3])*(1-2*test[:,None])
        stress.append([amount,brier_score_loss(test,prob(values)),brier_score_loss(test,prob(adv))])
    curves=[]
    for contract in ["Month-to-month","One year","Two year"]:
        sub=df[df.Contract==contract]
        survival=1.
        curve=[]
        for month in range(73):
            risk=(sub.tenure>=month).sum()
            events=((sub.tenure==month)&sub.Churn.eq("Yes")).sum()
            if risk: survival*=1-events/risk
            curve.append([int(risk),int(events),float(survival)])
        curves.append(curve)
    result=dict(models=record,sets=sets,km=curves,stress=stress,credible=float(np.mean(high-low)),
                disagreement=int((np.ptp(b,axis=1)>.3).sum()),test=len(te),calibration=len(va))
    Path("lib/deep6.json").write_text(json.dumps(result,default=float,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    with threadpool_limits(1):
        run()
