"""GulfSignal benchmark. Only aggregated held-out results leave the training environment."""
from importlib.metadata import version
import json
from pathlib import Path
import numpy as np
import pandas as pd
import optuna
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, brier_score_loss, silhouette_score, adjusted_rand_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.ensemble import HistGradientBoostingClassifier, StackingClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from threadpoolctl import threadpool_limits
from backend.train import DATA, NUM, CAT, FIELDS

def pipeline(learner, fields=FIELDS):
    prep=ColumnTransformer([
        ("numbers",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),[k for k in NUM if k in fields]),
        ("levels",OneHotEncoder(handle_unknown="ignore",sparse_output=False),[k for k in CAT if k in fields])])
    return make_pipeline(prep,learner)

def folds(x,y,g,n):
    return list(StratifiedGroupKFold(n,shuffle=True,random_state=42).split(x,y,g))

def run():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    df=pd.read_csv(DATA)
    df.TotalCharges=pd.to_numeric(df.TotalCharges,errors="coerce")
    x=df[FIELDS]
    y=df.Churn.eq("Yes").to_numpy(int)
    g=pd.util.hash_pandas_object(x,index=False).to_numpy()
    rng=np.random.default_rng(42)
    pred={}
    study_log=[]
    for fold,(a,b) in enumerate(folds(x,y,g,5)):
        assert not set(g[a]) & set(g[b])
        train=x.iloc[a]
        inner=folds(train,y[a],g[a],3)
        def boost(**p):
            return pipeline(HistGradientBoostingClassifier(random_state=42,max_iter=75,**p))
        def tune(trial):
            m=boost(max_leaf_nodes=trial.suggest_int("max_leaf_nodes",4,20),
                    learning_rate=trial.suggest_float("learning_rate",.025,.15,log=True),
                    l2_regularization=trial.suggest_float("l2_regularization",.1,10,log=True))
            return cross_val_score(m,train,y[a],cv=inner,scoring="average_precision").mean()
        study=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=42,n_startup_trials=4))
        study.optimize(tune,n_trials=9)
        study_log.append(study.best_params)
        lr=pipeline(LogisticRegression(max_iter=500))
        xgb=pipeline(XGBClassifier(n_estimators=100,max_depth=3,learning_rate=.06,n_jobs=1,random_state=42))
        cat=CatBoostClassifier(depth=5,iterations=110,learning_rate=.06,verbose=False,random_seed=42,thread_count=1,allow_writing_files=False,cat_features=CAT)
        models={"Logistic":lr,"XGBoost":xgb,
            "LightGBM":pipeline(LGBMClassifier(n_estimators=100,num_leaves=9,verbosity=-1,n_jobs=1,random_state=42)),
            "CatBoost":cat,"Tuned histogram":boost(**study.best_params),
            "Stack":StackingClassifier([("linear",lr),("tree",xgb)],cv=inner),
            "Without billing":pipeline(LogisticRegression(max_iter=500),[f for f in FIELDS if "Charges" not in f]),
            "Without contract":pipeline(LogisticRegression(max_iter=500),[f for f in FIELDS if f!="Contract"])}
        for name,m in models.items():
            m.fit(train,y[a])
            pred.setdefault(name,np.zeros(len(y)))[b]=m.predict_proba(x.iloc[b])[:,1]
        print("Outer fold",fold+1,flush=True)
    _,idx=np.unique(g,return_inverse=True)
    blocks=np.split(np.argsort(idx),np.cumsum(np.bincount(idx))[:-1])
    boot=[np.concatenate([blocks[j] for j in rng.integers(len(blocks),size=len(blocks))]) for _ in range(300)]
    table=[]
    for name,p in pred.items():
        auc=np.array([roc_auc_score(y[i],p[i]) for i in boot])
        if name=="Logistic":
            base=auc
        table.append(dict(name=name,auc=roc_auc_score(y,p),ap=average_precision_score(y,p),loss=log_loss(y,p),
            brier=brier_score_loss(y,p),ci=np.quantile(auc,[.025,.975]).tolist(),delta=np.quantile(auc-base,[.025,.975]).tolist(),
            bins=np.histogram(p,bins=100,range=(0,1))[0].tolist(),events=np.histogram(p[y==1],bins=100,range=(0,1))[0].tolist()))
    z=pipeline(LogisticRegression())[0].fit_transform(x)
    pc=PCA(n_components=3,random_state=42)
    u=pc.fit_transform(z)
    segments=[]
    for name,algo in [("K-means",KMeans(4,n_init=15,random_state=42)),("Gaussian mixture",GaussianMixture(4,random_state=42)),
                      ("Ward",AgglomerativeClustering(4)),("DBSCAN",DBSCAN(eps=1.25,min_samples=45))]:
        labels=algo.fit_predict(z)
        groups=[]
        for k in np.unique(labels):
            a=labels==k
            if a.sum()<15:continue
            groups.append(dict(id=int(k),n=int(a.sum()),rate=y[a].mean(),months=df.tenure[a].mean(),charge=df.MonthlyCharges[a].mean(),
                               point=u[a].mean(0).tolist()))
        ok=labels>=0
        segments.append(dict(name=name,groups=groups,noise=int((~ok).sum()),silhouette=silhouette_score(z[ok],labels[ok],sample_size=1500,random_state=42) if len(set(labels[ok]))>1 else None))
    result=dict(n=len(y),events=int(y.sum()),profiles=len(blocks),table=table,settings=study_log,segments=segments,
                variance=pc.explained_variance_ratio_.tolist(),versions={k:version(k) for k in ["scikit-learn","lightgbm","xgboost","catboost","optuna"]})
    Path("lib/frontier.json").write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")

if __name__=="__main__":
    with threadpool_limits(1):
        run()
