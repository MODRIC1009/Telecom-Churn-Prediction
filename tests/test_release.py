import json
from pathlib import Path
import pytest
from backend.coverage import compact, CODES

def test_research_partitions():
    result=json.loads(Path("lib/experiments.json").read_text())
    assert sum(result["reference"])==result["train"]==4225
    assert result["test"]==sum(result["raw"]["matrix"])==1409
    assert len(result["trials"])==12
    assert result["gain"][-1]["capture"]==1
    assert result["raw"]["auc"]==result["calibrated"]["auc"]

def test_indicator_contract():
    rows=[dict(geoAreaCode=c,series="IT_MOB_5GNTWK",source="ITU",timePeriodStart=2024,
               value=90,indicator=["9.c.1"],attributes=dict(Units="PERCENT",Nature="C"),footnotes=[""]) for c in CODES]
    def encode():
        return json.dumps(dict(totalPages=1,totalElements=len(rows),data=rows)).encode()
    assert len(compact(encode())["rows"])==6
    rows[0]["value"]=101
    with pytest.raises(ValueError):
        compact(encode())
    rows[0]["value"]=90
    rows.append(rows[0])
    with pytest.raises(ValueError):
        compact(encode())

def test_revision_flags():
    from backend.monitor import changes
    assert changes({"X":1},{"X":1})==[]
    assert len(changes({"X":1},{"X":2,"Y":None}))==2
