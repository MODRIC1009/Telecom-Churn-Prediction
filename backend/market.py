"""Produce aligned country panels and rolling-origin backtests. No filling missing data."""
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge

IDS = ["IT.CEL.SETS","IT.NET.BBND","IT.CEL.SETS.P2","IT.NET.USER.ZS","SP.POP.TOTL"]
CODES = ["ARE","SAU","BHR","KWT","OMN","QAT"]


def read():
    panel = {c:{} for c in CODES}
    sources = []
    for indicator in IDS:
        file = Path("data/market",indicator+".json")
        meta, rows = json.loads(file.read_text(encoding="utf-8-sig"))
        if isinstance(rows,dict):
            rows = rows["value"]
        assert meta["pages"]==1 and len(rows)==meta["total"]
        sources.append(dict(id=indicator,updated=meta["lastupdated"],sha=hashlib.sha256(file.read_bytes()).hexdigest()))
        for row in rows:
            c,year,v = row["countryiso3code"], int(row["date"]),row["value"]
            assert c in CODES and row["indicator"]["id"]==indicator
            assert v is None or (np.isfinite(v) and v>=0)
            item = panel[c].setdefault(year,[])
            assert len(item)==len(sources)-1
            item.append(v)
    for rows in panel.values():
        assert all(len(rows[y])==5 for y in range(2000,2026))
    return panel,sources


def study(panel,c):
    def mobile(code,y):
        return panel[code][y][0]
    def features(code,y):
        a,b,d,e=[mobile(code,y-i) for i in range(4,0,-1)]
        return [np.log(b/a),np.log(d/b),np.log(e/d)]
    trials=[]
    for y in range(2018,2027):
        # Fit log growth with earlier labels from the other five markets.
        pairs=[(o,t) for o in CODES if o!=c for t in range(2009,y)]
        reg=Ridge(alpha=.5).fit([features(o,t) for o,t in pairs],
            [np.log(mobile(o,t)/mobile(o,t-1)) for o,t in pairs])
        last=mobile(c,y-1)
        trend=last+(last-mobile(c,y-4))/3
        pooled=last*np.exp(reg.predict([features(c,y)])[0])
        trials.append(dict(year=y,actual=mobile(c,y) if y<=2025 else None,
                           previous=last,trend=round(trend),transfer=round(pooled)))
    return trials


if __name__=="__main__":
    panel,sources=read()
    Path("lib/market.json").write_text(json.dumps(dict(panel=panel,sources=sources,
        studies={c:study(panel,c) for c in CODES}),allow_nan=False,indent=2))
