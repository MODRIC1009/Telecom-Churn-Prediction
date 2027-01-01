"""Aggregate diagnostics for the deployed logistic sample model."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from backend.train import DATA, NUM, FIELDS, design


def run():
    model = json.loads(Path("lib/model.json").read_text())
    schema = model["schema"]
    df = pd.read_csv(DATA)
    df.TotalCharges = pd.to_numeric(df.TotalCharges, errors="coerce")
    y = df.Churn.eq("Yes").to_numpy(int)
    fit, test = train_test_split(np.arange(len(y)), test_size=.2, random_state=42, stratify=y)
    fit, _ = train_test_split(fit, test_size=.25, random_state=42, stratify=y[fit])
    x = design(df, schema)
    w = np.asarray(schema["weights"])
    assert np.allclose(x[fit].mean(axis=0), schema["means"])
    logit = x[test] @ w + schema["bias"]
    auc = roc_auc_score(y[test], logit)
    assert np.isclose(auc, model["report"]["Logistic regression"]["test"]["auc"])
    rng = np.random.default_rng(18)
    cols = {}
    i = 0
    for field in FIELDS:
        n = 1 if field in NUM else len(schema["levels"][field])
        cols[field] = np.arange(i, i+n)
        i += n
    vals = (x[test] - schema["means"]) * w
    rows = []
    for field, ix in cols.items():
        contrib = vals[:, ix].sum(axis=1)
        v = []
        for level in schema["levels"].get(field, np.quantile(df[field].dropna(), [.05,.25,.5,.75,.95]).tolist() if field in NUM else []):
            if field in NUM:
                mean, sd, _ = schema["stats"][field]
                encoded = np.array([(level-mean)/sd])
            else:
                encoded = np.array([int(s==level) for s in schema["levels"][field]])
            adjusted = logit + (encoded-x[test][:, ix]) @ w[ix]
            v.append(dict(level=str(level),risk=expit(adjusted).mean()))
        rows.append(dict(field=field,shap=np.abs(contrib).mean(),curve=v))
    groups = {k:ix for k,ix in cols.items() if k not in ("InternetService","OnlineSecurity","TechSupport")}
    groups["Internet + security + support"] = np.concatenate([cols[k] for k in ("InternetService","OnlineSecurity","TechSupport")])
    permutations = []
    for k, ix in groups.items():
        c = vals[:, ix].sum(axis=1)
        drops = [auc-roc_auc_score(y[test],logit-c+rng.permutation(c)) for _ in range(30)]
        permutations.append(dict(field=k,drop=np.mean(drops),sd=np.std(drops)))
    baseline = expit(logit)
    audit = []
    for key in ["SeniorCitizen","Contract","Dependents"]:
        for label in schema["levels"][key]:
            mask = df[key].iloc[test].astype(str).to_numpy()==label
            p, actual = baseline[mask], y[test][mask]
            audit.append(dict(field=key,level=label,n=int(mask.sum()),observed=actual.mean(),mean=p.mean(),
                              fpr=(p[actual==0]>=.5).mean(),fnr=(p[actual==1]<.5).mean()))
    Path("lib/explain.json").write_text(json.dumps(dict(rows=rows,permutations=permutations,audit=audit),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    run()
