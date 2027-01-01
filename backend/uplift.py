"""Estimate uplift on a public randomized retail experiment. Export aggregates only."""
from pathlib import Path
import hashlib
import json
import sys
import urllib.request

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from threadpoolctl import threadpool_limits

URL = "https://github.com/maks-sh/scikit-uplift-data/releases/download/hillstrom-v1/hillstorm_no_indices.csv.gz"
SOURCE = Path(".tmp/hillstrom.csv.gz")
SHA = "bab6578f60db5d792f1c2372c502f029152a5249cf5ea84390f3b7f885d7234f"


def run():
    if "--download" in sys.argv:
        SOURCE.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, SOURCE)
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected Hillstrom archive")
    frame = pd.read_csv(SOURCE)
    assert len(frame) == 64000
    # Conditional on these two equally randomized arms, assignment probability is 1/2.
    d = frame[frame.segment.isin(["Mens E-Mail", "No E-Mail"])].reset_index(drop=True)
    a = (d.segment == "Mens E-Mail").to_numpy(int)
    x = pd.get_dummies(d[["recency","history","mens","womens","zip_code","newbie","channel"]]).to_numpy(float)
    train, test = train_test_split(np.arange(len(d)), test_size=.4, stratify=a, random_state=2027)
    result = dict(source=URL, digest=SHA, n=len(d), train=len(train), test=len(test), outcomes=[])
    for target in ("visit", "conversion"):
        y = d[target].to_numpy(float)
        trees = []
        rng = np.random.default_rng(22)
        # Honest forest of treatment effects. Structure and effect estimation samples are disjoint per tree.
        from sklearn.tree import DecisionTreeRegressor
        for i in range(180):
            sample = rng.permutation(train)
            structure, estimation = np.array_split(sample, 2)
            tree = DecisionTreeRegressor(min_samples_leaf=280, max_depth=5, max_features=.75, random_state=i)
            tree.fit(x[structure], (4*a[structure]-2)*y[structure])
            leaves = tree.apply(x[estimation])
            means = []
            for arm in [0,1]:
                mask = a[estimation] == arm
                counts = np.bincount(leaves[mask], minlength=tree.tree_.node_count)
                sums = np.bincount(leaves[mask], weights=y[estimation][mask], minlength=len(counts))
                means.append(sums/np.maximum(1, counts))
            trees.append((means[1]-means[0])[tree.apply(x[test])])
        estimates = np.mean(trees, axis=0)
        response = RandomForestRegressor(n_estimators=80, min_samples_leaf=120, random_state=42).fit(x[train],y[train]).predict(x[test])
        z = y[test]*(4*a[test]-2)
        groups = [y[test][a[test]==arm] for arm in (0,1)]
        ate = groups[1].mean()-groups[0].mean()
        margin = 1.96*np.sqrt(sum(v.var(ddof=1)/len(v) for v in groups))
        area = {}
        curves = {}
        for label, scores in [("forest",estimates),("response",response)]:
            ranked = z[np.argsort(-scores,kind="stable")]
            gain = np.r_[0,ranked.cumsum()]/len(test)
            baseline = np.linspace(0,gain[-1],len(gain))
            area[label] = dict(auuc=float(np.trapezoid(gain,dx=1/len(test))),
                               qini=float(np.trapezoid(gain-baseline,dx=1/len(test))))
            curves[label] = gain[np.rint(np.linspace(0,len(test),21)).astype(int)].tolist()
        result["outcomes"].append(dict(target=target, control=groups[0].mean(), treated=groups[1].mean(),
            ate=ate, lo=ate-margin, hi=ate+margin, area=area, curves=curves))
    Path("lib/uplift.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
