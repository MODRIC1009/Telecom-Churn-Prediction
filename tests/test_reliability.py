from pathlib import Path
import json
import math
from backend.registry import validate


def load(name):
    return json.loads(Path("lib", name+".json").read_bytes())


def test_new_artifacts():
    r = load("reliability")
    assert r["selected"] == min(r["models"], key=lambda m:m["validation"])["name"]
    assert len(r["learning"]) == 5 and len(r["cov"])==len(load("model")["schema"]["weights"])+1
    assert 0 < r["rejected"] < 1409 and r["limit"] > 0
    assert 0 < r["projection"]["trust"] <= 1
    assert validate()["challenger"] == r["selected"]


def test_historical_ranges():
    models=load("horizon")["models"]
    assert len(models)==7
    for countries in models.values():
        for i,regional in enumerate(countries["GCC"]):
            assert math.isclose(regional["value"],sum(rows[i]["value"] for c,rows in countries.items() if c!="GCC"))
            for rows in countries.values():
                r=rows[i]
                assert r["count"]==14-i and r["mae"]>=0
                assert 0<=r["lower"]<=r["value"]<=r["upper"]


def test_randomized_retail_trial():
    r=load("uplift")
    assert r["n"]==r["test"]+r["train"]==42613
    for a in r["outcomes"]:
        assert math.isclose(a["treated"]-a["control"],a["ate"])
        assert a["lo"] < a["ate"] < a["hi"]
        assert a["curves"]["response"][-1]==a["curves"]["forest"][-1]
        assert all(len(c)==21 and c[0]==0 for c in a["curves"].values())
