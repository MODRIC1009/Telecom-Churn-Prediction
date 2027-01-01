import json
from pathlib import Path

import numpy as np
import pytest

from backend.public_benchmark import FEATURES, SHA, partitions, study, summarize, read_data


def test_profile_partitions():
    x = np.repeat(np.arange(60), 2).reshape(-1, 1)
    groups, splits = partitions(x, np.tile([0, 1], 60))
    assert len(splits) == 5
    test_indices = []
    for train, test in splits:
        assert not set(groups[train]).intersection(groups[test])
        test_indices.extend(test)
    assert sorted(test_indices) == list(range(len(x)))


def test_public_metrics_and_exclusions():
    result = json.loads(Path("lib/public-benchmark.json").read_text())
    assert result["features"] == FEATURES
    assert not set(FEATURES) & {"Status", "Churn", "Customer Value", "Age", "Age Group"}
    assert result["sha256"] == SHA
    assert sum(result["folds"]) == result["rows"] == 3150
    for model in result["models"].values():
        assert 0 <= model["auc"] <= 1
        assert 0 <= model["ap"] <= 1
        assert 0 <= model["brier"] <= 1
        last = result["rows"]
        for threshold, flagged, hit in model["levels"]:
            assert 0 <= hit <= min(result["events"], flagged)
            assert flagged <= last
            last = flagged
    y = np.array([0, 0, 1, 1])
    assert summarize(y, np.array([.1, .7, .5, .2]))["levels"][9] == [50, 2, 1]


def test_benchmark_reproduction_when_downloaded():
    path = Path(".tmp/uci-churn.zip")
    if not path.exists():
        pytest.skip("Optional public dataset is not stored in Git")
    result = study(read_data(path))
    frozen = json.loads(Path("lib/public-benchmark.json").read_text())
    for name, metrics in result["models"].items():
        assert frozen["models"][name]["levels"] == metrics["levels"]
        assert frozen["models"][name]["auc"] == pytest.approx(metrics["auc"])
