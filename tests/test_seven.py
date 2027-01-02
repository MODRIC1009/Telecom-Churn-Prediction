import json
from pathlib import Path
from fastapi.testclient import TestClient
from backend.api import app


def load(name):
    return json.loads(Path("lib",name+".json").read_bytes())


def test_siting_and_resilience():
    for c,groups in load("siting7").items():
        total=sum(v[3] for v in load("geo6")[c])
        for k,group in zip([3,5,7,9,12],groups,strict=True):
            for s in group.values():
                assert len(set(s["sites"]))==k
                assert 0<=s["remaining"]<=s["covered"]<=group["MILP"]["covered"]<=total
                assert s["redundant"]<=s["covered"]


def test_global_data():
    world=load("world7")
    assert len(world["data"])==30
    for years in world["data"].values():
        assert len(years)==26
        assert all(len(vals)==5 for vals in years.values())


def test_reports():
    r=load("advanced7")
    assert len(r["models"])==6
    assert all(0<m["brier"]<1 and 0<m["auc"]<1 for m in r["models"].values())
    assert all(a>=b for a,b in zip(r["curve"],r["curve"][1:]))
    assert all(0<=n<=min(a,b) for _,a,b,n in r["alerts"])
    assert [v["year"] for v in r["annual"]]==list(range(2020,2026))


def test_offline_feed():
    c=TestClient(app)
    assert c.get("/v1/demo/events?count=0").status_code==422
    items=[json.loads(s) for s in c.get("/v1/demo/events?count=10&rate=500").text.splitlines()]
    assert len(items)==10 and sum(r["outage"] for r in items)==2 and all(r["synthetic"] for r in items)
