import json
from pathlib import Path
import numpy as np
from backend.pipeline import gate, study, DATA, TARGET, predict, SCHEMA
from threadpoolctl import threadpool_limits


def test_pipeline():
    champion=json.loads(TARGET.read_bytes())
    assert gate(champion["test"],champion["prior"],champion["drift"])
    assert len(champion["weights"])==len(SCHEMA["weights"])
    assert np.isfinite(predict(champion,np.zeros((2,len(champion["weights"]))))).all()
    with threadpool_limits(1):
        candidate,ok=study(DATA.read_bytes(),None)
        assert ok
        assert not gate(candidate["test"],candidate["test"],0)
        assert not gate(candidate["test"],None,.3)
        assert not gate({**candidate["test"],"group":.1},None,0)


def test_public_sources():
    cells=json.loads(Path("lib/cells.json").read_bytes())
    assert len(cells)==6
    assert sum(sum(group.values()) for market in cells.values() for group in market.values())==673069
    trial=json.loads(Path("lib/orange.json").read_bytes())
    assert trial["assigned"]==9010 and trial["n"]==11896
    assert abs(trial["effect"])<trial["margin"]
    assert len({round(m["gain"][-1],10) for m in trial["models"].values()})==1
    transfer=json.loads(Path("lib/transfer.json").read_bytes())
    assert len(transfer)==8 and all(0<r["auc"]<1 for r in transfer)
