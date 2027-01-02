"""Isolated champion for the synthetic scenario tool. No writes to the audited scorer."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from backend.train import DATA, FIELDS, design

URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
TARGET = Path("public/champion.json")
SCHEMA = json.loads(Path("lib/model.json").read_bytes())["schema"]


def digest(raw):
    return hashlib.sha256(raw.replace(b"\r",b"").strip()).hexdigest()


def metrics(y,p,g):
    return dict(auc=roc_auc_score(y,p),brier=brier_score_loss(y,p),
                gap=abs(y.mean()-p.mean()),
                group=max(abs((y[i]-p[i]).mean()) for i in (g,~g)))


def gate(m, old, drift):
    return (m["auc"]>=.80 and m["brier"]<=.16 and m["gap"]<=.04 and m["group"]<=.07
            and drift<=.25 and (old is None or (m["brier"]<old["brier"]-.0001
            and m["auc"]>=old["auc"]-.002 and m["group"]<=old["group"]+.01)))


def predict(model,x):
    return 1/(1+np.exp(-np.clip(x@model["weights"]+model["bias"],-40,40)))


def study(raw,previous):
    df = pd.read_csv(io.BytesIO(raw))
    if not (7000<=len(df)<=100000 and df.customerID.is_unique and df.customerID.notna().all()
            and set(df.Churn)=={"Yes","No"} and .1<df.Churn.eq("Yes").mean()<.5):
        raise ValueError("Population check failed")
    df.TotalCharges=pd.to_numeric(df.TotalCharges.replace(r"^\s*$",np.nan,regex=True))
    if df.TotalCharges.isna().mean()>.01:
        raise ValueError("Missing totals")
    for k,opts in SCHEMA["levels"].items():
        if not set(df[k].astype(str))<=set(opts):
            raise ValueError(k)
    for k,limit in zip(["tenure","MonthlyCharges","TotalCharges"],[72,120,9000]):
        if not df[k].fillna(-1 if k!="TotalCharges" else 0).between(0,limit).all():
            raise ValueError(k)
    # Identical predictor profiles always share a partition.
    ids=df[FIELDS].astype(str).fillna("missing").agg("|".join,axis=1)
    fold=ids.map(lambda s:int(hashlib.sha256(s.encode()).hexdigest()[:8],16)%10).to_numpy()
    train,val,test=fold<6,(fold>=6)&(fold<8),fold>=8
    x,y,g=design(df,SCHEMA),df.Churn.eq("Yes").to_numpy(int),df.SeniorCitizen.to_numpy()==1
    if any(min(i.sum(),(g&i).sum(),(~g&i).sum())<100 for i in (train,val,test)):
        raise ValueError("Insufficient group support")
    ref=design(pd.read_csv(DATA).assign(TotalCharges=lambda d:pd.to_numeric(d.TotalCharges,errors="coerce")),SCHEMA)
    shift=abs(x.mean(0)-ref.mean(0))/np.maximum(.05,ref.std(0))
    def evaluate(model,i):
        return metrics(y[i],predict(model,x[i]),g[i])
    trials=[]
    for c in (.01,.1,1.,10.):
        model=LogisticRegression(alpha=1/c,max_iter=500).fit(x[train],y[train])
        candidate=dict(C=c,bias=model.intercept_[0],weights=model.coef_[0].tolist())
        trials.append(dict(**candidate,val=evaluate(candidate,val)))
    best=min(trials,key=lambda a:a["val"]["brier"])
    results=evaluate(best,test)
    old=evaluate(previous,test) if previous else None
    report=dict(**best,source=digest(raw),rows=len(df),test=results,prior=old,
                drift=float(shift.max()),splits=[int(i.sum()) for i in (train,val,test)],
                trials=[dict(C=t["C"],**t["val"]) for t in trials])
    return report,gate(results,old,report["drift"])


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument("--refresh",action="store_true")
    args=parser.parse_args()
    raw=urlopen(URL,timeout=40).read(15000000) if args.refresh else DATA.read_bytes()
    previous=json.loads(TARGET.read_bytes()) if TARGET.exists() else None
    if args.refresh and not previous:
        raise ValueError("Missing incumbent")
    if previous and previous["source"]==digest(raw):
        print("Source unchanged")
        return
    report,approved=study(raw,previous)
    print(json.dumps(report["test"]),report["drift"],approved)
    Path(".tmp").mkdir(exist_ok=True)
    payload=json.dumps(report,indent=2,allow_nan=False)+"\n"
    Path(".tmp/candidate.json").write_text(payload)
    if not approved:
        raise ValueError("Promotion blocked")
    TARGET.write_text(payload)


if __name__=="__main__":
    with threadpool_limits(1):
        run()
