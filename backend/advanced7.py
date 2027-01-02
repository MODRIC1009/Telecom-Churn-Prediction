"""Reproducible CPU experiments for the research hub. No model auto-promotion."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score,brier_score_loss
from sklearn.linear_model import LogisticRegression
import torch
from torch import nn
import torch.nn.functional as F
from threadpoolctl import threadpool_limits
from backend.train import DATA,design

torch.manual_seed(76)
torch.set_num_threads(1)
rng=np.random.default_rng(76)


class Expert(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.gate=nn.Linear(d,3)
        self.experts=nn.ModuleList([nn.Sequential(nn.Linear(d,12),nn.ReLU(),nn.Linear(12,1)) for _ in range(3)])

    def forward(self,x):
        return (self.gate(x).softmax(1)*torch.cat([m(x) for m in self.experts],1)).sum(1,keepdim=True)


class Attention(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.embed=nn.Linear(d,16)
        self.key=nn.Linear(32,1)
        self.head=nn.Linear(16,1)

    def forward(self,x):
        v=self.embed(x)
        scores=F.leaky_relu(self.key(torch.cat([v[:,0:1].expand_as(v),v],2)))
        return self.head(F.elu((scores.softmax(1)*v).sum(1)))


class Temporal(nn.Module):
    # Compact temporal fusion variant for a shared sequence of annual growth rates.
    def __init__(self):
        super().__init__()
        self.select=nn.Linear(3,3)
        self.rnn=nn.LSTM(3,12,batch_first=True)
        self.attn=nn.MultiheadAttention(12,3,batch_first=True)
        self.gate=nn.Linear(12,24)
        self.head=nn.Linear(12,1)

    def forward(self,x):
        h,_=self.rnn(x*self.select(x).softmax(2))
        a,_=self.attn(h[:,-1:],h,h)
        return self.head(h[:,-1]+F.glu(self.gate(a[:,0]),dim=-1)).flatten()


def temporal():
    panel=json.loads(Path("lib/world7.json").read_bytes())["data"]
    samples=[]
    for c,series in panel.items():
        for year in range(2007,2026):
            v=np.array([[series[str(i)][j] for j in [3,4,0]] for i in range(year-7,year+1)],float)
            if np.isfinite(v).all() and v.min()>0:
                g=np.diff(np.log(v),axis=0)*10
                samples.append((c,year,g[:-1],g[-1,0]))
    x=torch.tensor(np.stack([s[2] for s in samples]),dtype=torch.float)
    y=torch.tensor([s[3] for s in samples],dtype=torch.float)
    years=np.array([s[1] for s in samples])
    reports=[]
    for yr in range(2020,2026):
        tr,te=np.where(years<yr)[0],np.where(years==yr)[0]
        net=Temporal()
        opt=torch.optim.Adam(net.parameters(),lr=.012)
        for _ in range(55):
            opt.zero_grad()
            F.smooth_l1_loss(net(x[tr]),y[tr]).backward()
            opt.step()
        with torch.no_grad():
            pred=net(x[te])
            def mae(p):
                return float((10*torch.abs(p-y[te])).mean())
            reports.append(dict(year=yr,n=len(te),fusion=mae(pred),flat=mae(0),trend=mae(x[te,-1,0])))
    return reports


def run():
    df=pd.read_csv(DATA)
    df.TotalCharges=pd.to_numeric(df.TotalCharges,errors="coerce")
    labels=df.Churn.eq("Yes").to_numpy(int)
    tr,te=train_test_split(np.arange(len(df)),test_size=.2,random_state=42,stratify=labels)
    tr,va=train_test_split(tr,test_size=.25,random_state=42,stratify=labels[tr])
    x=torch.tensor(design(df,json.loads(Path("lib/model.json").read_bytes())["schema"]),dtype=torch.float)
    y=torch.tensor(labels,dtype=torch.float)
    sensitive=torch.tensor(df.SeniorCitizen.to_numpy(),dtype=torch.long)
    aux=torch.tensor(df.PaperlessBilling.eq("Yes").to_numpy(),dtype=torch.float)
    d=x.shape[1]
    near=tr[NearestNeighbors(n_neighbors=7).fit(x[tr]).kneighbors(x,return_distance=False)]
    nb=np.array([a[a!=i][:6] for i,a in enumerate(near)])
    graph=torch.cat([x[:,None],x[nb]],1)
    out={}
    def fit(key,net,z,target=y,epochs=18):
        opt=torch.optim.AdamW(net.parameters(),lr=.009)
        weights=torch.ones(2)/2
        for _ in range(epochs):
            for b in np.array_split(rng.permutation(tr),20):
                opt.zero_grad()
                pred=net(z[b])
                loss=F.binary_cross_entropy_with_logits(pred[:,0],target[b],reduction="none")
                if key=="Group DRO":
                    group=torch.stack([loss[sensitive[b]==i].mean() for i in range(2)])
                    weights=(weights.log()+.04*group.detach()).softmax(0)
                    obj=(group*weights).sum()
                elif key=="Multi-task":
                    obj=loss.mean()+.25*F.binary_cross_entropy_with_logits(pred[:,1],aux[b])
                else:
                    obj=loss.mean()
                obj.backward()
                opt.step()
        with torch.no_grad():
            score=net(z).sigmoid()[:,0]
            p=score[te].numpy()
            out[key]=dict(auc=float(roc_auc_score(labels[te],p)),brier=float(brier_score_loss(labels[te],p)),
                          worst=max(float(np.mean((labels[te]-p)[sensitive[te].numpy()==i]**2)) for i in range(2)),
                          params=sum(v.numel() for v in net.parameters()))
            return score
    teacher=fit("Mixture of experts",Expert(d),x)
    fit("Distilled linear",nn.Linear(d,1),x,.3*y+.7*teacher,35)
    fit("Graph attention",Attention(d),graph)
    fit("Group DRO",nn.Linear(d,1),x)
    fit("Multi-task",nn.Sequential(nn.Linear(d,24),nn.ReLU(),nn.Linear(24,2)),x)
    encoder=nn.Sequential(nn.Linear(d,18),nn.ReLU(),nn.Linear(18,10))
    decoder=nn.Sequential(nn.Linear(5,18),nn.ReLU(),nn.Linear(18,d))
    opt=torch.optim.Adam([*encoder.parameters(),*decoder.parameters()],lr=.008)
    for _ in range(28):
        for b in np.array_split(rng.permutation(tr),24):
            opt.zero_grad()
            mu,lv=encoder(x[b]*(torch.rand(x[b].shape)>.12)).chunk(2,1)
            z=mu+torch.randn_like(mu)*torch.exp(.5*lv)
            loss=F.mse_loss(decoder(z),x[b])+.003*(lv.exp()+mu.square()-1-lv).mean()
            loss.backward()
            opt.step()
    with torch.no_grad():
        emb=encoder(x)[:,:5]
        err=((decoder(emb)-x)**2).mean(1).numpy()
    fit("Frozen VAE probe",nn.Linear(5,1),emb,epochs=45)
    iso=-IsolationForest(n_estimators=120,random_state=76).fit(x[tr]).score_samples(x)
    alerts=[]
    for q in [.9,.95,.975,.99]:
        a,b=[v[te]>np.quantile(v[va],q) for v in (err,iso)]
        alerts.append([q,int(a.sum()),int(b.sum()),int((a&b).sum())])
    # Illustrative discrete-time likelihood. Exclude tenure and both charge columns.
    duration=torch.tensor(np.minimum(11,df.tenure.to_numpy()//6))
    hazard=nn.Sequential(nn.Linear(d-3,14),nn.ReLU(),nn.Linear(14,12))
    opt=torch.optim.Adam(hazard.parameters(),lr=.015)
    def nll(ix):
        h=hazard(x[ix,3:])
        k=torch.arange(12)[None,:]
        return (F.binary_cross_entropy_with_logits(h,(k==duration[ix,None])*y[ix,None],reduction="none")*(k<=duration[ix,None])).sum(1).mean()
    for _ in range(50):
        opt.zero_grad()
        nll(tr).backward()
        opt.step()
    with torch.no_grad():
        curve=(1-hazard(x[te,3:]).sigmoid()).cumprod(1).mean(0).tolist()
        likelihood=float(nll(te))
    return dict(models=out,alerts=alerts,curve=curve,nll=likelihood,annual=temporal())


if __name__=="__main__":
    with threadpool_limits(1):
        r=run()
    Path("lib/advanced7.json").write_text(json.dumps(r,allow_nan=False,indent=2)+"\n")
    print(r["models"],r["annual"][-1])
