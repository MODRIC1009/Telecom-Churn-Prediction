"""Bottom-up annual forecasts. No assumptions about within-year seasonality."""
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import BayesianRidge
from sklearn.ensemble import GradientBoostingRegressor
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.structural import UnobservedComponents
from statsmodels.tsa.holtwinters import Holt
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
import warnings

def paths(y):
    scale = y[-1]
    a = y/scale
    horizon = np.arange(1,6)
    trends = np.arange(len(a))[:,None]
    bayes = BayesianRidge().fit(trends,a)
    def fitted(estimator, **kw):
        model = estimator.fit(**kw)
        if not model.mle_retvals.get("converged",False):
            return np.ones(5)
        return model.forecast(5)
    preds = {
        "Persistence":np.ones(5),
        "Bayesian trend":bayes.predict((len(a)-1+horizon)[:,None]),
        "ARIMA (1,1,0)":fitted(ARIMA(a,order=(1,1,0),enforce_stationarity=True)),
        "Local level":fitted(UnobservedComponents(a,level="local level"),disp=False),
        "Damped Holt":Holt(a,damped_trend=True,initialization_method='heuristic').fit(optimized=False,smoothing_level=.6,smoothing_trend=.3,damping_trend=.85).forecast(5)
    }
    diffs=np.diff(a)
    lag=np.lib.stride_tricks.sliding_window_view(diffs,4)
    reg=GradientBoostingRegressor(n_estimators=30,max_depth=2,random_state=42).fit(lag[:,:3],lag[:,3])
    steps=list(diffs)
    for _ in horizon:
        steps.append(reg.predict([steps[-3:]])[0])
    preds["Lag boosting"]=1+np.cumsum(steps[-5:])
    preds["Median ensemble"]=np.median(list(preds.values()),axis=0)
    return {k:scale*np.maximum(0,p) for k,p in preds.items()}


def run():
    panel=json.loads(Path("lib/market.json").read_text())["panel"]
    forecasts={}
    notes=[]
    for country,years in panel.items():
        y=np.array([years[str(i)][0] for i in range(2000,2026)],float)
        assert np.isfinite(y).all()
        with warnings.catch_warnings(record=True) as logs:
            warnings.simplefilter("always",ConvergenceWarning)
            forecasts[country]=[paths(y[:i]) for i in range(12,len(y)+1)]
        notes.append([country,sum(issubclass(m.category,ConvergenceWarning) for m in logs)])
    series={c:np.array([v[str(i)][0] for i in range(2000,2026)]) for c,v in panel.items()}
    series["GCC"]=sum(series.values())
    results={}
    for name in forecasts["ARE"][-1]:
        f={c:np.stack([r[name] for r in folds]) for c,folds in forecasts.items()}
        f["GCC"]=sum(f.values())
        results[name]={}
        for country,actual in series.items():
            arr=[]
            for j in range(5):
                err=actual[12+j:]-f[country][:-(j+1),j]
                radius=np.sort(abs(err))[min(len(err)-1,int(np.ceil((len(err)+1)*.8))-1)]
                pred=f[country][-1,j]
                arr.append(dict(value=float(pred),lower=float(max(0,pred-radius)),upper=float(pred+radius),
                                mae=float(abs(err).mean()),count=len(err)))
            results[name][country]=arr
    Path("lib/horizon.json").write_text(json.dumps(dict(models=results,warnings=notes),allow_nan=False,indent=2)+"\n")

if __name__=="__main__":
    with threadpool_limits(1):
        run()
