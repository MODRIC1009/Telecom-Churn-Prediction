"""Independent checks against the public aggregates, with no network calls."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score, brier_score_loss
from threadpoolctl import threadpool_limits

from backend import scientist9 as lab


report = json.loads(lab.OUT.read_bytes())


def test_lineage_and_independent_baseline():
    df = pd.read_csv(lab.DATA)
    y = df.Churn.eq("Yes").to_numpy(int)
    fit, valid, test = lab.split(y)
    assert len(set(fit) | set(valid) | set(test)) == len(df)
    for ix, row in zip([fit, valid, test], report["splits"]):
        assert len(ix) == row["n"]
        assert lab.digest(ix.astype("<i8").tobytes()) == row["sha"]
    for key, file in [("IBM", lab.DATA), ("World", Path("lib/world7.json"))]:
        assert lab.digest(file.read_bytes().replace(b"\r\n", b"\n")) == report["sources"][key]
    for name, sha in {**report["modules"], "scientist9": report["recipe"]}.items():
        data = Path("backend", name + ".py").read_bytes()
        assert lab.digest(data.replace(b"\r\n", b"\n")) == sha
    with threadpool_limits(1):
        x, z, names = lab.prepare(df.iloc[fit], df.iloc[test])
        p = lab.risk(lab.logistic().fit(x, y[fit]), z)
    assert not any(k.startswith(("Churn", "customerID")) for k in names)
    baseline = report["models"][0]
    assert abs(roc_auc_score(y[test], p) - baseline["auc"]) < 1e-6
    assert abs(brier_score_loss(y[test], p) - baseline["brier"]) < 1e-6
    assert sum(r["n"] for r in baseline["bins"]) == len(test)


def test_fold_isolation_and_feature_allowlist():
    df = pd.read_csv(lab.DATA)
    train, holdout = df.iloc[:300], df.iloc[300:400]
    for mode in ["base", "both", "cross", "log", "noContract", "noTenure"]:
        x, z, keys = lab.prepare(train, holdout, mode)
        masked = holdout.assign(Churn="changed", customerID="changed")
        a, b, names = lab.prepare(train.assign(Churn="other"), masked, mode)
        assert names == keys and np.array_equal(a, x) and np.array_equal(b, z)
        other = holdout.assign(MonthlyCharges=1e9, Contract="unseen")
        a, _, names = lab.prepare(train, other, mode)
        assert keys == names and np.array_equal(a, x)


def test_search_accounting_and_controls():
    eligible = [x for x in report["trials"] if not x["mode"].startswith("no")]
    assert len(eligible) == 14
    assert min(eligible, key=lambda t: t["brier"]) == report["selected"]
    for trial in report["trials"]:
        assert len(trial["folds"]) == 4
        assert trial["brier"] == pytest.approx(np.mean(trial["folds"]))
    for model in report["models"]:
        for c in model["thresholds"]:
            assert c["tp"] + c["fp"] + c["tn"] + c["fn"] == 1409
    assert .4 < report["models"][-1]["auc"] < .6
    for row in report["pairs"]:
        assert row["p"] <= row["holm"] <= 1
        assert row["lo"] <= row["delta"] <= row["hi"]
    assert all(g["control"] and g["treated"] for g in report["causal"]["groups"])
    assert sum(g["control"] + g["treated"] for g in report["causal"]["groups"]) == 4759
    assert report["causal"]["policies"][0]["gain"] == 0
    assert report["stream"]["forgetting"] == pytest.approx(
        report["stream"]["steps"][47]["original"] - report["stream"]["steps"][23]["original"]
    )


def test_forecast_has_no_future_calibration_and_replay_detects_change():
    panel = json.loads(Path("lib/world7.json").read_bytes())["data"]
    before = lab.rolling(panel)
    panel["ARE"]["2025"][0] = 99999
    after = lab.rolling(panel)
    assert before[:-3] == after[:-3]
    assert [x["radius"] for x in before] == [x["radius"] for x in after]
    assert before[-1]["mae"] != after[-1]["mae"]
    with pytest.raises(ValueError):
        lab.compare({"auc": .5}, {"auc": .6})
