"""Orange Belgium randomized retention study. Publish summary statistics only."""
from pathlib import Path
import hashlib
import json
import sys
from urllib.request import urlretrieve
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

URL = "https://dl.dropboxusercontent.com/s/27kyinnh9jcjdcg/churn_uplift_anonymized.csv"
SHA = "1a4cc47345ffae2fdeb46de6dbeeba918d4a7ded02e98b8b7c2f3e3ae5c9740e"
FILE = Path(".tmp/orange.csv")


def fit(x, y):
    return ExtraTreesRegressor(n_estimators=52, min_samples_leaf=65,
                               max_features=.22, random_state=57).fit(x, y)


def forest(x, t, y, xt, p):
    rng = np.random.default_rng(58)
    preds = []
    for i in range(100):
        a, b = np.array_split(rng.permutation(len(t)), 2)
        tree = DecisionTreeRegressor(min_samples_leaf=350, max_depth=4, max_features=.25, random_state=i)
        tree.fit(x[a], (t[a]-p)*y[a]/(p*(1-p)))
        ids = tree.apply(x[b])
        means = []
        for arm in (0, 1):
            mask = t[b] == arm
            counts = np.bincount(ids[mask], minlength=tree.tree_.node_count)
            sums = np.bincount(ids[mask], weights=y[b][mask], minlength=len(counts))
            means.append(np.divide(sums, counts, out=np.full_like(sums, y[b][mask].mean()), where=counts>0))
        preds.append((means[1]-means[0])[tree.apply(xt)])
    return np.mean(preds, axis=0)


def dr(y, t, m0, m1, p):
    return m1-m0 + t*(y-m1)/p - (1-t)*(y-m0)/(1-p)


def run():
    if "--download" in sys.argv:
        FILE.parent.mkdir(exist_ok=True)
        urlretrieve(URL, FILE)
    if hashlib.sha256(FILE.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected trial digest")
    d = pd.read_csv(FILE)
    tr, te = train_test_split(np.arange(len(d)), test_size=.4, random_state=56, stratify=d.t)
    t, y = d.t.to_numpy(), -d.y.to_numpy(float)
    arms = [y[t==j] for j in (0, 1)]
    effect = arms[1].mean()-arms[0].mean()
    margin = 1.96*np.sqrt(sum(g.var(ddof=1)/len(g) for g in arms))
    f = d.drop(columns=["y","t"])
    x = pd.get_dummies(f.iloc[tr], dtype=float)
    xt = pd.get_dummies(f.iloc[te], dtype=float).reindex(columns=x.columns, fill_value=0).to_numpy(float)
    x, yt, tt, y, t = x.to_numpy(float), y[te], t[te], y[tr], t[tr]
    p = t.mean()
    a,b = t==0,t==1
    m0,m1 = fit(x[a], y[a]), fit(x[b], y[b])
    single = fit(np.c_[x,t], y)
    pseudo = np.zeros(len(y))
    for i,j in StratifiedKFold(4,shuffle=True,random_state=5).split(x,t):
        mu = [fit(x[i][t[i]==k], y[i][t[i]==k]).predict(x[j]) for k in (0,1)]
        pseudo[j] = dr(y[j],t[j],*mu,p)
    scores = {
        "S": single.predict(np.c_[xt,np.ones(len(te))])-single.predict(np.c_[xt,np.zeros(len(te))]),
        "T": m1.predict(xt)-m0.predict(xt),
        "X": p*fit(x[a],m1.predict(x[a])-y[a]).predict(xt)+(1-p)*fit(x[b],y[b]-m0.predict(x[b])).predict(xt),
        "DR": fit(x,pseudo).predict(xt),
        "Forest": forest(x,t,y,xt,p)
    }
    z = dr(yt,tt,m0.predict(xt),m1.predict(xt),p)
    metrics = {}
    for key, values in scores.items():
        order = np.argsort(-values,kind="stable")
        gain = np.r_[0,z[order].cumsum()]/len(te)
        idx = np.rint(np.linspace(0,len(te),21)).astype(int)
        radius = [1.96*np.std(np.where(np.arange(len(te))<k,z[order],0),ddof=1)/np.sqrt(len(te)) for k in idx]
        area = np.trapezoid(gain,dx=1/len(te))
        metrics[key] = dict(auuc=area,qini=area-gain[-1]/2,gain=gain[idx].tolist(),radius=radius)
    result = dict(sha=SHA,n=len(d),test=len(te),assigned=int(d.t.sum()),rates=[-g.mean() for g in arms],
                  effect=effect,margin=margin,models=metrics)
    Path("lib/orange.json").write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    print(effect,margin,{k:v["qini"] for k,v in metrics.items()})


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
