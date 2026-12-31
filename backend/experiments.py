"""Cross-validate on training data only, tune an operating point on validation and audit on test."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from backend.train import CAT, DATA, FIELDS, NUM, evaluate, scores, design


def run():
    frame = pd.read_csv(DATA)
    frame.TotalCharges = pd.to_numeric(frame.TotalCharges, errors="coerce")
    y = frame.Churn.eq("Yes").to_numpy(int)
    train, test = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=42)
    train, val = train_test_split(train, test_size=.25, stratify=y[train], random_state=42)
    x = frame[FIELDS]
    pre = ColumnTransformer([
        ("scale", make_pipeline(SimpleImputer(strategy="median"),StandardScaler()), NUM),
        ("categories", OneHotEncoder(handle_unknown="ignore",sparse_output=False),CAT)])
    learner = HistGradientBoostingClassifier(random_state=42,learning_rate=.06,early_stopping=False)
    pipe = make_pipeline(pre, learner)
    grid = GridSearchCV(pipe, {
        "histgradientboostingclassifier__max_leaf_nodes":[5,12,20],
        "histgradientboostingclassifier__max_iter":[60,120],
        "histgradientboostingclassifier__l2_regularization":[0.,5.]},
        scoring="average_precision", cv=StratifiedKFold(4, shuffle=True, random_state=104),
        error_score="raise")
    grid.fit(x.iloc[train],y[train])
    trials = []
    cv = grid.cv_results_
    for params,mean,sd in zip(cv["params"],cv["mean_test_score"],cv["std_test_score"]):
        trials.append({**{k.split("__")[-1]:v for k,v in params.items()},"ap":mean,"sd":sd})
    # Use validation to estimate a monotonic sigmoid calibration. Never refit on test outcomes.
    def logits(ix):
        return grid.decision_function(x.iloc[ix]).reshape(-1,1)
    calibrator=LogisticRegression(alpha=.001).fit(logits(val),y[val])
    raw=grid.predict_proba(x.iloc[test])[:,1]
    calibrated=calibrator.predict_proba(logits(test))[:,1]
    schema=json.loads(Path("lib/model.json").read_text())["schema"]
    features=design(frame,schema)
    p=1/(1+np.exp(-(features@np.array(schema["weights"])+schema["bias"])))
    # Explore a hypothetical 3:1 missed-churn to false-alarm cost ratio.
    def cost(t):
        _,fp,fn,_=evaluate(y[val],p[val],t)["matrix"]
        return fp+3*fn
    threshold=min([i/100 for i in range(5,96)],key=cost)
    def deciles(prob):
        return np.histogram(prob,bins=np.linspace(0,1,11))[0].tolist()
    curves=[]
    for i in range(1,21):
        order=np.argsort(-p[test],kind="stable")[:int(np.ceil(len(test)*i/20))]
        curves.append(dict(reach=i/20,precision=y[test][order].mean(),capture=float(y[test][order].sum()/y[test].sum())))
    out=dict(trials=sorted(trials,key=lambda r:-r["ap"]),raw=scores(y[test],raw),
        calibrated=scores(y[test],calibrated),threshold=threshold,operating=evaluate(y[test],p[test],threshold),
        reference=deciles(p[train]),gain=curves,selection="training_cv_average_precision",
        train=len(train),validation=len(val),test=len(test))
    Path("lib/experiments.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    print(out["trials"][0],out["threshold"],out["operating"],out["raw"],out["calibrated"])


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
