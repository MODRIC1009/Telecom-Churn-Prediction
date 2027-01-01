import json
from pathlib import Path


def test_frontier_contract():
    data = json.loads(Path("lib/frontier.json").read_text())
    assert data["n"] == 7043 and data["profiles"] == 6947
    assert len(data["settings"]) == 5 and len(data["table"]) == 8
    for row in data["table"]:
        assert sum(row["bins"]) == data["n"]
        assert sum(row["events"]) == data["events"]
        assert len(row["bins"]) == len(row["events"]) == 100
        assert all(0 <= e <= n for e, n in zip(row["events"], row["bins"]))
        assert 0 < row["brier"] < 1 and 0 < row["ap"] < 1
        assert row["ci"][0] < row["auc"] < row["ci"][1]
    assert data["table"][0]["delta"] == [0, 0]
    for run in data["segments"]:
        assert sum(g["n"] for g in run["groups"]) <= data["n"]
        assert all(g["n"] >= 15 and len(g["point"]) == 3 for g in run["groups"])
