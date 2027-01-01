"""Reproduce the independent UCI telecom study. Only aggregate results leave .tmp."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

URL = "https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip"
SHA = "90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1"
FEATURES = ["Call Failure", "Complains", "Subscription Length", "Charge Amount",
            "Seconds of Use", "Frequency of use", "Frequency of SMS",
            "Distinct Called Numbers", "Tariff Plan"]


def read_data(file):
    with ZipFile(file) as archive:
        info = archive.getinfo("Customer Churn.csv")
        if info.file_size != 131728:
            raise ValueError("Unexpected UCI file size")
        raw = archive.read(info)
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("UCI release changed. Review the source before fitting.")
    df = pd.read_csv(io.BytesIO(raw))
    df.columns = [" ".join(c.split()) for c in df.columns]
    return df


def partitions(x, y):
    groups = np.unique(x, axis=0, return_inverse=True)[1].ravel()
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(x, y, groups))
    for train, test in folds:
        if set(groups[train]) & set(groups[test]):
            raise ValueError("Overlapping feature profiles")
    return groups, folds


def summarize(y, risk):
    levels = []
    for threshold in range(5, 100, 5):
        flagged = risk >= threshold / 100
        levels.append([threshold, int(flagged.sum()), int(y[flagged].sum())])
    return dict(auc=roc_auc_score(y, risk), ap=average_precision_score(y, risk),
                brier=brier_score_loss(y, risk), levels=levels)


def study(df):
    x = df[FEATURES].to_numpy(dtype=float)
    y = df["Churn"].to_numpy(dtype=int)
    groups, folds = partitions(x, y)
    scores = {name: np.full(len(y), np.nan) for name in ["logistic", "boosting"]}
    baseline = np.empty(len(y))
    with threadpool_limits(limits=1):
        for train, test in folds:
            baseline[test] = y[train].mean()
            models = {
                "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
                "boosting": HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15,
                    min_samples_leaf=20, l2_regularization=1, early_stopping=False, random_state=42),
            }
            for key, model in models.items():
                model.fit(x[train], y[train])
                scores[key][test] = model.predict_proba(x[test])[:, 1]
    return dict(source=URL, sha256=SHA, rows=len(y), events=int(y.sum()),
                profiles=len(np.unique(groups)), folds=[len(test) for _, test in folds],
                features=FEATURES, baselineBrier=brier_score_loss(y, baseline),
                models={name: summarize(y, risk) for name, risk in scores.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Fetch the licensed UCI release")
    args = parser.parse_args()
    archive = Path(".tmp/uci-churn.zip")
    if args.download:
        archive.parent.mkdir(exist_ok=True)
        with urlopen(URL, timeout=45) as response:
            payload = response.read(1_000_000)
        read_data(io.BytesIO(payload))
        archive.write_bytes(payload)
    result = study(read_data(archive))
    Path("lib/public-benchmark.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["rows"], result["events"], result["profiles"], result["folds"], result["baselineBrier"])
    for key, metrics in result["models"].items():
        print(key, metrics["auc"], metrics["ap"], metrics["brier"], metrics["levels"][9])
