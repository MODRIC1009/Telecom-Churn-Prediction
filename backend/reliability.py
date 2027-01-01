"""Extended reliability study, restricted to sample data. No individual rows exported."""
from pathlib import Path
import json
import time
import pickle
import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss, adjusted_rand_score
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.manifold import trustworthiness
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from backend.train import DATA, FIELDS, design


def run():
    model = json.loads(Path("lib/model.json").read_text())
    frame = pd.read_csv(DATA)
    frame.TotalCharges = pd.to_numeric(frame.TotalCharges, errors="coerce")
    x = design(frame,model["schema"])
    y = frame.Churn.eq("Yes").to_numpy(int)
    a,b = train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=42)
    a,v = train_test_split(a,test_size=.25,stratify=y[a],random_state=42)
    rng = np.random.default_rng(874)
    reports = []
    models = [("Logistic", LogisticRegression(max_iter=1500)),
              ("Weighted logistic", LogisticRegression(max_iter=1500,class_weight="balanced")),
              ("Additive boosting", ExplainableBoostingClassifier(interactions=6,outer_bags=5,max_rounds=1200,n_jobs=1,random_state=42))]
    for name,m in models:
        start=time.perf_counter()
        m.fit(x[a],y[a])
        train_ms=1000*(time.perf_counter()-start)
        start=time.perf_counter()
        for _ in range(10):
            p=m.predict_proba(x[b])[:,1]
        latency=(time.perf_counter()-start)*100
        pv=m.predict_proba(x[v])[:,1]
        reports.append(dict(name=name,ms=train_ms,inference=latency,kb=len(pickle.dumps(m))/1024,
            validation=brier_score_loss(y[v],pv),auc=roc_auc_score(y[b],p),
            brier=brier_score_loss(y[b],p),loss=log_loss(y[b],p),ap=average_precision_score(y[b],p)))
    labels=list(model["schema"]["stats"])
    for k,values in model["schema"]["levels"].items():
        labels.extend(k+" = "+str(t) for t in values)
    interactions=[dict(pair=[labels[k] for k in term],importance=float(imp)) for term,imp in zip(m.term_features_,m.term_importances()) if len(term)==2]
    print("models",flush=True)
    learning=[]
    for frac in [.1,.25,.5,.75,1.0]:
        idx=a if frac==1 else train_test_split(a,train_size=frac,random_state=10,stratify=y[a])[0]
        fit=LogisticRegression(max_iter=1500).fit(x[idx],y[idx])
        learning.append(dict(n=len(idx),train=roc_auc_score(y[idx],fit.predict_proba(x[idx])[:,1]),
            validation=roc_auc_score(y[v],fit.predict_proba(x[v])[:,1])))
    data=np.vstack([x[a],x[b]])
    split=np.r_[np.zeros(len(a)),np.ones(len(b))]
    adv=cross_val_predict(RandomForestClassifier(random_state=11,n_estimators=70,min_samples_leaf=25),data,split,
        method="predict_proba",cv=StratifiedKFold(4,shuffle=True,random_state=42))[:,1]
    distances=np.min(((x[:,None,:]-np.array(model["schema"]["centers"]))**2).sum(axis=2),axis=1)
    limit=float(np.quantile(distances[a],.99))
    predictions=[]
    for i in range(80):
        sel=rng.choice(a,len(a))
        lr=LogisticRegression(max_iter=1000).fit(x[sel],y[sel])
        predictions.append(np.r_[lr.intercept_,lr.coef_[0]])
    pc=KMeans(4,n_init=10,random_state=42).fit(x[a])
    stability=[adjusted_rand_score(pc.predict(x[b]),KMeans(4,n_init=10,random_state=i).fit(x[rng.choice(a,len(a))]).predict(x[b])) for i in range(10)]
    result=dict(models=reports,interactions=interactions,learning=learning,adversarial=roc_auc_score(split,adv),
        limit=limit,rejected=int((distances[b]>limit).sum()),cov=np.cov(np.vstack(predictions).T).round(9).tolist(),
        stability=stability,selected=min(reports,key=lambda r:r["validation"])["name"])
    print("diagnostics",flush=True)
    embedding(x,y,result)


def embedding(x,y,result):
    import umap
    from sklearn.decomposition import PCA
    rng=np.random.default_rng(72)
    coords=umap.UMAP(n_neighbors=25,random_state=42,n_jobs=1).fit_transform(x)
    pcs=PCA(n_components=2).fit_transform(x)
    labels=HDBSCAN(min_cluster_size=100,min_samples=15).fit_predict(x)
    sample=rng.choice(len(x),1000,replace=False)
    result["projection"]=dict(noise=int(sum(labels<0)),trust=trustworthiness(x[sample],coords[sample],n_neighbors=10),
        groups=[dict(id=int(k),n=int(sum(labels==k)),rate=float(y[labels==k].mean()),
        umap=coords[labels==k].mean(axis=0).tolist(),pca=pcs[labels==k].mean(axis=0).tolist()) for k in np.unique(labels) if sum(labels==k)>=15])
    Path("lib/reliability.json").write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    with threadpool_limits(1):
        run()
