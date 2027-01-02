"""Transfer stress test using the shared tenure-in-months feature only."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import train_test_split
from backend.public_benchmark import read_data
from backend.train import DATA


def run():
    iran=read_data(Path(".tmp/uci-churn.zip"))
    telco=pd.read_csv(DATA)
    sources={"IBM":(telco.tenure,telco.Churn.eq("Yes").astype(int)),
             "UCI":(iran["Subscription Length"],iran.Churn)}
    splits={}
    for k,(x,y) in sources.items():
        splits[k]=train_test_split(x.to_numpy().reshape(-1,1),y.to_numpy(),test_size=.3,random_state=24,stratify=y)
    results=[]
    for key,(x,_,y,_) in splits.items():
        for target,(u,v,_,z) in splits.items():
            # Laplace smoothed target-to-source ratios in 6-month bins
            bins=np.arange(0,79,6)
            def freq(a):
                h=np.histogram(a,bins)[0]+1
                return h/h.sum()
            weights=(freq(u)/freq(x))[x[:,0]//6]
            for adapted in [False,True]:
                model=LogisticRegression().fit(x,y,sample_weight=weights if adapted else None)
                p=model.predict_proba(v)[:,1]
                results.append(dict(source=key,target=target,adapted=adapted,n=len(z),
                                    auc=roc_auc_score(z,p),brier=brier_score_loss(z,p)))
    Path("lib/transfer.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    run()
