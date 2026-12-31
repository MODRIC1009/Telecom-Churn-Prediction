import json
import hashlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from fastapi.testclient import TestClient
from backend.api import app,MODEL,MARKET
from backend.train import DATA,FIELDS,design
from backend.market import read,study

client=TestClient(app)


def test_parity():
    df=pd.read_csv(DATA)
    assert hashlib.sha256(DATA.read_bytes().replace(b"\r\n",b"\n")).hexdigest()==MODEL["digest"]
    df.TotalCharges=pd.to_numeric(df.TotalCharges,errors="coerce")
    y=df.Churn.eq("Yes").to_numpy(int)
    fit,test=train_test_split(np.arange(len(y)),test_size=.2,random_state=42,stratify=y)
    fit,val=train_test_split(fit,test_size=.25,random_state=42,stratify=y[fit])
    assert [len(fit),len(val),len(test)]==MODEL["counts"]
    x=design(df,MODEL["schema"])
    m=LogisticRegression(max_iter=1500).fit(x[fit],y[fit])
    for i in test[:25]:
        row=df.iloc[i][FIELDS].to_dict()
        if pd.isna(row["TotalCharges"]):
            continue
        r=client.post("/v1/score",json=row)
        assert r.status_code==200 and r.json()["researchOnly"]
        assert abs(r.json()["score"]-m.predict_proba(x[[i]])[0,1])<1e-5


def test_contract():
    row=pd.read_csv(DATA).iloc[0][FIELDS].to_dict()
    assert client.post("/v1/score",json=row).status_code==200
    for delta in ({"customerID":"abc"},{"InternetService":"No"},{"tenure":-1},{"Contract":"missing"}):
        assert client.post("/v1/score",json={**row,**delta}).status_code==422
    assert client.get("/v1/markets/abc").status_code==404
    assert client.get("/health").json()["markets"]==6


def test_market():
    panel,sources=read()
    assert sources==MARKET["sources"]
    assert json.loads(json.dumps(panel))==MARKET["panel"]
    for c,rows in panel.items():
        assert study(panel,c)==MARKET["studies"][c]
        assert all(rows[y][0] and rows[y][4] for y in range(2000,2026))
    assert sum(d[2025][0] for d in panel.values())==102072027


def test_no_future_labels():
    panel,_=read()
    before=study(panel,"OMN")
    for rows in panel.values():
        rows[2025][0]*=2
    after=study(panel,"OMN")
    assert before[-2]["transfer"]==after[-2]["transfer"]
    assert before[-2]["actual"]!=after[-2]["actual"]
