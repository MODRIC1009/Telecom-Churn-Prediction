"""CPU reference study. Publish aggregates only. Run from the repository root."""
import argparse
import hashlib
import json
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import sklearn
import scipy
from scipy.special import expit
from scipy.stats import norm, rankdata, ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from backend.train import DATA, CAT, NUM, FIELDS
from backend import orange, public_benchmark as uci

SEED = 901
OUT = Path("lib/scientist9.json")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def split(y):
    train, test = train_test_split(np.arange(len(y)), test_size=.2, random_state=42, stratify=y)
    fit, valid = train_test_split(train, test_size=.25, random_state=42, stratify=y[train])
    return fit, valid, test


def features(frame, mode="base"):
    # An allowlist before any transformation excludes identifiers and outcomes.
    d = frame[FIELDS].copy()
    d["TotalCharges"] = pd.to_numeric(d.TotalCharges, errors="coerce")
    if mode in ("log", "both"):
        d["durationLog"] = np.log1p(d.tenure)
        d["lifetimeLog"] = np.log1p(d.TotalCharges)
    if mode in ("cross", "both"):
        d["spendGap"] = d.MonthlyCharges - d.TotalCharges / d.tenure.clip(lower=1)
        d["monthlyExposure"] = d.tenure * d.MonthlyCharges
    if mode == "noTenure":
        d = d.drop(columns=["tenure"])
    if mode == "noContract":
        d = d.drop(columns=["Contract"])
    return pd.get_dummies(d, columns=[k for k in CAT if k in d], dtype=float)


def prepare(train, other, mode="base"):
    x = features(train, mode)
    z = features(other, mode).reindex(columns=x.columns, fill_value=0)
    fill = x.median()
    scaler = StandardScaler().fit(x.fillna(fill))
    return scaler.transform(x.fillna(fill)), scaler.transform(z.fillna(fill)), list(x.columns)


def logistic(c=1):
    return LogisticRegression(alpha=1/c, max_iter=600, tol=1e-7)


def risk(model, x):
    return model.predict_proba(x)[:, 1]


def search(frame, y):
    modes = ["base", "log", "cross", "both", "noTenure", "noContract"]
    folds = list(StratifiedKFold(4, shuffle=True, random_state=SEED).split(frame, y))
    cache, trials = {}, []

    def score(mode, power):
        if mode not in cache:
            cache[mode] = [prepare(frame.iloc[i], frame.iloc[j], mode)[:2] for i, j in folds]
        loss = []
        for (i, j), (a, b) in zip(folds, cache[mode]):
            p = risk(logistic(10.**power).fit(a, y[i]), b)
            loss.append(float(np.mean((p-y[j])**2)))
        trials.append(dict(mode=mode, power=float(power), brier=float(np.mean(loss)), folds=loss))

    for mode in modes:
        score(mode, 0)
    # GP expected improvement on a finite grid. Ablations are diagnostics only.
    candidates = [(m, p) for m in modes[:4] for p in np.arange(-3, 2.01, .5) if p != 0]

    def encode(m, p):
        return [float(m in ("log", "both")), float(m in ("cross", "both")), p/2]

    for _ in range(10):
        eligible = [t for t in trials if t["mode"] in modes[:4]]
        gp = GaussianProcessRegressor(kernel=Matern(nu=2.5), optimizer=None, alpha=.0001, normalize_y=True)
        gp.fit([encode(t["mode"], t["power"]) for t in eligible], [t["brier"] for t in eligible])
        mean, sd = gp.predict([encode(*v) for v in candidates], return_std=True)
        diff = min(t["brier"] for t in eligible) - mean
        z = diff / np.maximum(sd, 1e-12)
        score(*candidates.pop(int(np.argmax(diff*norm.cdf(z)+sd*norm.pdf(z)))))
    best = min((t for t in trials if t["mode"] in modes[:4]), key=lambda t: t["brier"])
    return trials, best


def context(x, y, q):
    distances, ix = NearestNeighbors(n_neighbors=64, algorithm="brute").fit(x).kneighbors(q)
    return np.column_stack([np.full(len(q), y.mean()), *(y[ix[:, :k]].mean(1) for k in (4, 16, 64)),
                            distances[:, 0]/np.maximum(distances[:, -1], 1e-8)])


def train_prior(d):
    rng = np.random.default_rng(SEED)
    meta, labels = [], []
    for _ in range(80):
        x = rng.normal(size=(320, d))
        w = rng.normal(size=d)
        score = x@w/np.linalg.norm(w) + x[:, 0]*x[:, 1]*rng.uniform(-1, 1)
        y = rng.binomial(1, expit(2*score+rng.uniform(-2, .5)))
        meta.append(context(x[:256], y[:256], x[256:]))
        labels.append(y[256:])
    return logistic().fit(np.vstack(meta), np.concatenate(labels))


def evaluate(y, p):
    auc = roc_auc_score(y, p)
    brier = brier_score_loss(y, p)
    # Independently check both metrics, including tied ranks.
    n = int(y.sum())
    ranks = (rankdata(p)[y == 1].sum()-n*(n+1)/2)/(n*(len(y)-n))
    if abs(auc-ranks)>1e-10 or abs(brier-sum((a-b)**2 for a,b in zip(y,p))/len(y))>1e-10:
        raise ArithmeticError("Metric parity failed")
    bins = []
    for group in np.array_split(np.argsort(p, kind="stable"), 10):
        bins.append(dict(n=len(group), predicted=p[group].mean(), actual=y[group].mean()))
    thresholds = []
    for cut in range(5,100,5):
        flag = p>=cut/100
        thresholds.append(dict(cut=cut,tp=int(y[flag].sum()),fp=int((1-y[flag]).sum()),
                               fn=int(y[~flag].sum()),tn=int((1-y[~flag]).sum())))
    return dict(auc=auc, brier=brier, thresholds=thresholds, ap=average_precision_score(y,p), bins=bins,
                ece=sum(b["n"]*abs(b["predicted"]-b["actual"]) for b in bins)/len(y))


def paired(y, reference, forecasts):
    rng = np.random.default_rng(SEED)
    ix = rng.integers(len(y), size=(2000, len(y)))
    results = []
    for name, p in forecasts.items():
        if name == "Logistic":
            continue
        delta = (y-p)**2 - (y-reference)**2
        samples = delta[ix].mean(axis=1)
        lo, hi = np.quantile(samples, [.025, .975])
        prob = (1+np.sum(np.abs(samples-delta.mean()) >= abs(delta.mean())))/(len(samples)+1)
        results.append(dict(name=name, delta=delta.mean(), lo=lo, hi=hi, p=prob))
    floor = 0
    for i, row in enumerate(sorted(results, key=lambda r:r["p"])):
        floor = max(floor, min(1., row["p"]*(len(results)-i)))
        row["holm"] = floor
    return results


def study(df):
    y = df.Churn.eq("Yes").to_numpy(int)
    fit, valid, test = split(y)
    train, labels = df.iloc[fit], y[fit]
    trials, best = search(train, labels)
    x, z, names = prepare(train, df.iloc[test])
    _, v, _ = prepare(train, df.iloc[valid])
    a, b, _ = prepare(train, df.iloc[test], best["mode"])
    _, u, _ = prepare(train, df.iloc[valid], best["mode"])
    rng = np.random.default_rng(SEED)
    scores, forecasts = [], {}
    for name, factory, xt, xv, xe, target in [
        ("Logistic", logistic, x,v,z,labels),
        ("Boosted trees", lambda:HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=10,learning_rate=.06,random_state=SEED),x,v,z,labels),
        ("GP search", lambda:logistic(10.**best["power"]),a,u,b,labels),
        ("Synthetic prior", None,x,v,z,labels),
        ("Shuffled labels", logistic,x,v,z,rng.permutation(labels))
    ]:
        t = time.perf_counter()
        if factory is None:
            model = train_prior(x.shape[1])
            predict = lambda rows: risk(model, context(xt,target,rows))
        else:
            model = factory().fit(xt,target)
            predict = lambda rows: risk(model,rows)
        fit_ms = (time.perf_counter()-t)*1000
        validation = brier_score_loss(y[valid],predict(xv))
        start = time.perf_counter()
        for _ in range(5):
            p = predict(xe)
        ms = (time.perf_counter()-start)*200
        forecasts[name] = p
        scores.append(dict(name=name, validation=validation, fitMs=fit_ms, batchMs=ms,
                           modelBytes=len(pickle.dumps(model))+((xt.nbytes+target.nbytes) if factory is None else 0),
                           matrixBytes=xt.nbytes+xe.nbytes+xv.nbytes, **evaluate(y[test],p)))
        if name=="Logistic":
            base = model
    groups = []
    for feature in ["SeniorCitizen", "Contract"]:
        for level in sorted(df.iloc[test][feature].unique()):
            mask = df.iloc[test][feature].to_numpy()==level
            groups.append(dict(feature=feature,level=str(level),n=int(mask.sum()),rate=y[test][mask].mean(),
                               loss=np.mean((forecasts["Logistic"][mask]-y[test][mask])**2)))
    stress = []
    for k in NUM:
        for shift in [-1,1]:
            changed = z.copy()
            changed[:,names.index(k)] += shift
            stress.append(dict(field=k,shift=shift,brier=brier_score_loss(y[test],risk(base,changed))))
    splits = [dict(n=len(g),sha=digest(g.astype("<i8").tobytes())) for g in (fit,valid,test)]
    return dict(splits=splits, trials=trials,selected=best,models=scores,
                pairs=paired(y[test],forecasts["Logistic"],forecasts), groups=groups,stress=stress,
                federated=federated(x,labels,z,y[test]),synthetic=synthetic(train,labels,df.iloc[test],y[test]),
                stream=continual(x,labels,z,y[test]))



def design(x):
    return np.column_stack([np.ones(len(x)),x])


def update(w,x,y):
    return w-.075*(x.T@(expit(x@w)-y)/len(x)+.002*w)


def federated(x,y,z,t):
    clients = np.array_split(np.argsort(x[:,0],kind="stable"),6)
    x,z = design(x),design(z)
    fits = []
    for dropout in (0,.25,.5,.75):
        rng = np.random.default_rng(SEED)
        w = np.zeros(x.shape[1])
        history = []
        for _ in range(24):
            active = [ix for ix in clients if rng.random()>=dropout]
            local = []
            for ix in active:
                v = w.copy()
                for _ in range(3):
                    v = update(v,x[ix],y[ix])
                local.append(v)
            if active:
                w = np.average(local,axis=0,weights=[len(ix) for ix in active])
            history.append(dict(active=len(active),brier=np.mean((expit(z@w)-t)**2)))
        fits.append(dict(dropout=dropout,rounds=history))
    return dict(rates=[y[ix].mean() for ix in clients],fits=fits)


def continual(x,y,z,t):
    # Synthetic label reversal on a known covariate slice. No held-out label enters training.
    rng = np.random.default_rng(SEED)
    ys = np.where(x[:,0]>0,1-y,y)
    ts = np.where(z[:,0]>0,1-t,t)
    x,z = design(x),design(z)
    w = np.zeros(x.shape[1])
    steps = []
    for phase, target in enumerate([y,ys,y]):
        for ix in np.array_split(rng.permutation(len(x)),24):
            before = np.mean((expit(x[ix]@w)-target[ix])**2)
            w = update(w,x[ix],target[ix])
            p = expit(z@w)
            steps.append(dict(phase=phase,prequential=before,original=np.mean((p-t)**2),shifted=np.mean((p-ts)**2)))
    return dict(steps=steps,forgetting=steps[47]["original"]-steps[23]["original"])


def synthetic(train,y,test,t):
    # Conditional product of empirical marginals, trained on fit rows only.
    rng = np.random.default_rng(SEED)
    raw = train[FIELDS].copy()
    raw.TotalCharges = pd.to_numeric(raw.TotalCharges, errors="coerce")
    raw = raw.fillna({"TotalCharges":raw.TotalCharges.median()})
    fake = raw.copy()
    for k in FIELDS:
        for group in (0,1):
            fake.loc[y==group,k] = rng.permutation(raw.loc[y==group,k].to_numpy())
    x,z,_ = prepare(fake,test)
    pred = risk(logistic().fit(x,y),z)
    originals = set(map(tuple,raw.to_numpy()))
    matches = sum(tuple(a) in originals for a in fake.to_numpy())
    corr = lambda d: d[NUM].corr().to_numpy()
    return dict(n=len(y), matches=matches, unique=len(fake.drop_duplicates()),
                ks=[ks_2samp(raw[k],fake[k]).statistic for k in NUM],
                corrGap=np.abs(corr(raw)-corr(fake)).max(),
                auc=roc_auc_score(t,pred),brier=brier_score_loss(t,pred))


def rolling(panel):
    # Predict next year's mobile subscriptions per 100 by persistence.
    rows = []
    for year in range(2020,2026):
        def changes(k):
            out = []
            for code,d in panel.items():
                a,b = (d[str(i)][0] for i in (k-1,k))
                if a is not None and b is not None:
                    out.append((code,b-a))
            return out
        calibration = np.abs([v for k in range(year-5,year) for _,v in changes(k)])
        now = changes(year)
        errors = np.abs([v for _,v in now])
        for nominal in (.5,.8,.95):
            idx = min(len(calibration),int(np.ceil((len(calibration)+1)*nominal)))-1
            radius = np.sort(calibration)[idx]
            rows.append(dict(year=year,nominal=nominal,radius=radius,n=len(now),calibration=len(calibration),
                             covered=int((errors<=radius).sum()),mae=errors.mean()))
    return rows


def transfer(df,iran):
    out = []
    datasets = {"IBM":(df.tenure.to_numpy(),df.Churn.eq("Yes").to_numpy(int)),
                "UCI":(iran["Subscription Length"].to_numpy(),iran.Churn.to_numpy(int))}
    # Only months of service and the binary churn encoding are shared.
    for src,(x,y) in datasets.items():
        if src=="IBM":
            tr,_,_=split(y)
        else:
            tr,_=uci.partitions(iran[uci.FEATURES].to_numpy(),y)[1][0]
        model = logistic().fit(x[tr,None],y[tr])
        for dst,(a,b) in datasets.items():
            if dst=="IBM":
                _,_,te=split(b)
            else:
                _,te=uci.partitions(iran[uci.FEATURES].to_numpy(),b)[1][0]
            p = risk(model,a[te,None])
            out.append(dict(source=src,target=dst,n=len(te),auc=roc_auc_score(b[te],p),brier=brier_score_loss(b[te],p)))
    return out


def trial(d):
    # Fix a treatment rule from training arm contrasts in four predictor strata.
    tr,te = train_test_split(np.arange(len(d)),test_size=.4,random_state=56,stratify=d.t)
    g = np.searchsorted(np.quantile(d.PC1.iloc[tr],[.25,.5,.75]),d.PC1)
    t,y = d.t.to_numpy(), d.y.to_numpy()
    groups = []
    for j in range(4):
        train,hold = tr[g[tr]==j],te[g[te]==j]
        control,treated = [y[hold[t[hold]==arm]] for arm in (0,1)]
        decision = bool(y[train[t[train]==0]].mean()>y[train[t[train]==1]].mean())
        effect = control.mean()-treated.mean()
        variance = sum(v.var(ddof=1)/len(v) for v in [control,treated])
        groups.append(dict(group=j+1,control=len(control),treated=len(treated),call=decision,
                           effect=effect,variance=variance))
    results = []
    for name in ("none","all","rule"):
        gain,var,share=0.,0.,0.
        for h in groups:
            if name=="all" or (name=="rule" and h["call"]):
                weight = (h["control"]+h["treated"])/len(te)
                share+=weight
                gain+=weight*h["effect"]
                var+=weight**2*h["variance"]
        margin = 1.96*np.sqrt(var)
        results.append(dict(name=name,share=share,gain=gain,lo=gain-margin,hi=gain+margin))
    return dict(groups=groups,policies=results)



def run():
    panel = Path("lib/world7.json")
    archive = Path(".tmp/uci-churn.zip")
    archive.parent.mkdir(exist_ok=True)
    for path,url in [(orange.FILE,orange.URL),(archive,uci.URL)]:
        if not path.exists():
            temp = path.with_suffix(".part")
            urlretrieve(url,temp)
            if path == archive:
                uci.read_data(temp)
            elif digest(temp.read_bytes())!=orange.SHA:
                raise ValueError("Unexpected Orange trial digest")
            temp.replace(path)
    if digest(orange.FILE.read_bytes())!=orange.SHA:
        raise ValueError("Unexpected Orange trial digest")
    iran = uci.read_data(archive)
    df = pd.read_csv(DATA)
    if not df.customerID.is_unique or set(df.Churn)!={"Yes","No"}:
        raise ValueError("Unexpected IBM schema")
    report = study(df)
    normalized = lambda path: digest(path.read_bytes().replace(b"\r\n",b"\n"))
    report.update(seed=SEED,version="9.0",recipe=normalized(Path(__file__)),
                  modules={s:normalized(Path("backend",s+".py")) for s in ["train","orange","public_benchmark"]},
                  versions=dict(scipy=scipy.__version__,numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__),
                  sources=dict(IBM=normalized(DATA),Orange=orange.SHA,UCI=uci.SHA,World=normalized(panel)),
                  rolling=rolling(json.loads(panel.read_bytes())["data"]),transfer=transfer(df,iran),
                  causal=trial(pd.read_csv(orange.FILE)))
    return report


def compare(a,b,path="report"):
    if isinstance(a,dict):
        if not isinstance(b,dict) or set(a)!=set(b):
            raise ValueError(path)
        for k in a:
            if k not in ("fitMs","batchMs","modelBytes"):
                compare(a[k],b[k],path+"."+k)
    elif isinstance(a,list):
        if len(a)!=len(b):
            raise ValueError(path)
        for i,(x,y) in enumerate(zip(a,b)):
            compare(x,y,f"{path}[{i}]")
    elif isinstance(a,float):
        if not np.isclose(a,b,atol=1e-6,rtol=0):
            raise ValueError(f"{path} {a} vs {b}")
    elif a!=b:
        raise ValueError(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--history",action="store_true",help="Summarize local study runs, including failures")
    args = parser.parse_args()
    log = Path(".tmp/scientist9-runs.jsonl")
    log.parent.mkdir(exist_ok=True)
    if args.history:
        rows = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
        print(json.dumps(dict(runs=len(rows),failed=sum(r["status"]=="failed" for r in rows),history=rows),indent=2))
        return
    record = dict(seed=SEED,verify=args.verify,status="failed",started=datetime.now(timezone.utc).isoformat(),
                  recipe=digest(Path(__file__).read_bytes().replace(b"\r\n",b"\n")))
    try:
        with threadpool_limits(1):
            report = run()
        content = json.dumps(report,allow_nan=False,indent=2)+"\n"
        if args.verify:
            compare(json.loads(OUT.read_bytes()),json.loads(content))
        else:
            OUT.write_text(content,encoding="utf-8")
        record.update(status="passed",brier={row["name"]:row["brier"] for row in report["models"]})
        for row in report["models"]:
            print(row["name"],round(row["auc"],5),round(row["brier"],5))
    except Exception as exc:
        record["error"] = type(exc).__name__
        raise
    finally:
        with log.open("a",encoding="utf-8") as f:
            print(json.dumps(record),file=f)


if __name__=="__main__":
    main()
