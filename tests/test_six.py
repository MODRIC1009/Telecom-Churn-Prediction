import json
from pathlib import Path


def data(name):
    return json.loads(Path("lib",name+"6.json").read_bytes())


def test_release_benchmarks():
    d=data("deep")
    assert len(d["models"])==6 and d["test"]==1409
    assert all(0<m["auc"]<1 and 0<m["brier"]<1 for m in d["models"].values())
    assert [r["q"] for r in d["sets"]]==sorted(r["q"] for r in d["sets"])
    assert sum(segment[0][0] for segment in d["km"])==7043
    for segment in d["km"]:
        assert all(a[2]>=b[2] and a[0]>=b[0] for a,b in zip(segment,segment[1:]))


def test_city_rasters():
    geo=data("geo")
    assert len(geo)==6
    panel=json.loads(Path("lib/market.json").read_bytes())["panel"]
    for code,rows in geo.items():
        for j,year in [(2,"2010"),(3,"2020")]:
            assert 0<sum(r[j] for r in rows)<=panel[code][year][4]
        assert len(rows)==576
        assert all(0<=r[1]<=255 and min(r[2:])>=0 for r in rows)
        assert max(r[3] for r in rows)>5000


def test_policy_budget_mask():
    d=data("policy")
    assert len(d["clients"])==6 and sum(x[0] for x in d["clients"])==4225
    for levels in d["policy"]:
        for actions in levels:
            assert all([0,1,3][a]<=i for i,a in enumerate(actions))
    assert sum(d["tenure"])==4225
    assert len(d["federated"])==len(d["central"])==30
