"""Train with a fixed validation and test split. Publish arithmetic and aggregates only."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, roc_auc_score, precision_score, recall_score, f1_score)
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

DATA = Path("data/telco_churn.csv")
NUM = ["tenure", "MonthlyCharges", "TotalCharges"]
CAT = ["SeniorCitizen", "Dependents", "Contract", "InternetService", "OnlineSecurity",
       "TechSupport", "PaymentMethod"]
FIELDS = NUM + CAT


def design(frame, schema):
    cols = []
    for key in NUM:
        mean, scale, median = schema["stats"][key]
        cols.append((frame[key].fillna(median) - mean) / scale)
    for key in CAT:
        cols.extend((frame[key].astype(str) == v).astype(float) for v in schema["levels"][key])
    return np.column_stack(cols)


def evaluate(y, p, threshold=.5):
    h = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, h, labels=[0,1]).ravel()
    return dict(precision=precision_score(y,h,zero_division=0), recall=recall_score(y,h),
                f1=f1_score(y,h), accuracy=accuracy_score(y,h), matrix=list(map(int,[tn,fp,fn,tp])))


def scores(y,p):
    k = int(np.ceil(len(y)*.1))
    return dict(auc=roc_auc_score(y,p),ap=average_precision_score(y,p),brier=brier_score_loss(y,p),
                top=float(y[np.argsort(-p,kind="stable")[:k]].mean()), **evaluate(y,p))


def train():
    df = pd.read_csv(DATA)
    assert df.customerID.is_unique and set(df.Churn)=={"Yes","No"}
    df.TotalCharges = pd.to_numeric(df.TotalCharges,errors="coerce")
    y = df.Churn.eq("Yes").to_numpy(int)
    fit, test = train_test_split(np.arange(len(y)),test_size=.2,random_state=42,stratify=y)
    fit, val = train_test_split(fit,test_size=.25,random_state=42,stratify=y[fit])
    d = df.iloc[fit]
    stats = {}
    for k in NUM:
        m = d[k].median()
        a = d[k].fillna(m)
        stats[k] = [a.mean(),a.std(ddof=0),m]
    schema = dict(stats=stats,levels={k: sorted(d[k].astype(str).unique()) for k in CAT})
    x = design(df,schema)
    models = {"Logistic regression":LogisticRegression(max_iter=1500),
              "Random forest":RandomForestClassifier(n_estimators=200,min_samples_leaf=6,random_state=42),
              "Extra trees":ExtraTreesClassifier(n_estimators=200,min_samples_leaf=5,random_state=42),
              "Histogram boosting":HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=12,learning_rate=.06,random_state=42)}
    report = {}
    for name, model in models.items():
        model.fit(x[fit],y[fit])
        report[name] = {k:scores(y[ix],model.predict_proba(x[ix])[:,1]) for k,ix in [('validation',val),('test',test)]}
    # Logistic model preselected for a small, transparent local runtime.
    model = models["Logistic regression"]
    p = model.predict_proba(x[test])[:,1]
    schema.update(weights=model.coef_[0].tolist(), bias=float(model.intercept_[0]),means=x[fit].mean(axis=0).tolist())
    km = KMeans(n_clusters=4,n_init=20,random_state=42).fit(x[fit])
    schema["centers"] = km.cluster_centers_.tolist()
    segments = []
    ids = km.predict(x[test])
    for i in range(4):
        rows = test[ids==i]
        segments.append(dict(count=len(rows),tenure=df.tenure.iloc[rows].mean(),
                             monthly=df.MonthlyCharges.iloc[rows].mean(),churn=y[rows].mean()))
    bins = []
    for i in range(10):
        mask = (p>=i/10)&(p<(i+1)/10)
        if mask.any():
            bins.append(dict(predicted=p[mask].mean(),observed=y[test][mask].mean(),n=int(mask.sum())))
    groups = []
    for k in ["Contract","SeniorCitizen","InternetService"]:
        for level in schema["levels"][k]:
            mask = df[k].iloc[test].astype(str).to_numpy()==level
            groups.append(dict(key=k,level=level,n=int(mask.sum()),**evaluate(y[test][mask],p[mask])))
    rng = np.random.default_rng(42)
    boot = [rng.integers(len(test),size=len(test)) for _ in range(300)]
    result = dict(schema=schema,report=report,segments=segments,bins=bins,groups=groups,
        thresholds=[dict(t=i/100,**evaluate(y[test],p,i/100)) for i in range(5,96)],
        counts=[len(fit),len(val),len(test)],rate=float(y[test].mean()),
        digest=hashlib.sha256(DATA.read_bytes().replace(b"\r\n",b"\n")).hexdigest(),
        interval=np.quantile([roc_auc_score(y[test][idx],p[idx]) for idx in boot],[.025,.975]).tolist())
    Path("lib/model.json").write_text(json.dumps(result,allow_nan=False,indent=2))
    # Artificial input combinations for cross-language parity. No source rows.
    examples=[]
    for i in range(20):
        row={key:values[i%len(values)] for key,values in schema["levels"].items()}
        row.update(tenure=str(1+i*3),MonthlyCharges=str(24+4*i),TotalCharges=str((1+i*3)*(24+4*i)))
        for service in ("TechSupport","OnlineSecurity"):
            row[service]="No internet service" if row["InternetService"]=="No" else ("Yes" if i%2 else "No")
        item=pd.DataFrame([row])
        item[NUM]=item[NUM].apply(pd.to_numeric)
        vector=design(item,schema)
        examples.append(dict(row=row,expected=float(model.predict_proba(vector)[0,1]),
                             cluster=int(km.predict(vector)[0]+1)))
    Path("tests/parity.json").write_text(json.dumps(examples,indent=2))
    print(json.dumps({k:v['test'] for k,v in report.items()},indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        train()
