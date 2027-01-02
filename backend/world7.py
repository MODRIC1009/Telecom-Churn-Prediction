"""Global benchmark panel, World Bank WDI country observations."""
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
import json
from pathlib import Path
import hashlib

CODES="ARE SAU BHR QAT OMN KWT GBR DEU FRA ESP ITA NLD USA CAN MEX SGP IDN MYS PHL THA VNM IND CHN KOR JPN AUS BRA ZAF EGY TUR".split()
IDS=["IT.CEL.SETS.P2","IT.NET.BBND.P2","IT.NET.USER.ZS","IT.CEL.SETS","SP.POP.TOTL"]


def fetch(key):
    link="https://api.worldbank.org/v2/country/"+";".join(CODES)+"/indicator/"+key+"?date=2000:2025&format=json&per_page=2000"
    path=Path(".tmp")/(key+"-world.json")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(urlopen(link,timeout=70).read())
    data=path.read_bytes()
    meta,rows=json.loads(data)
    assert len(rows)==meta["total"]==len(CODES)*26
    return dict(link=link,updated=meta["lastupdated"],sha=hashlib.sha256(data).hexdigest()),rows


if __name__=="__main__":
    out={c:{str(y):[] for y in range(2000,2026)} for c in CODES}
    sources=[]
    with ThreadPoolExecutor(3) as pool:
        for key,(meta,entries) in zip(IDS,pool.map(fetch,IDS)):
            sources.append(meta)
            for r in entries:
                assert r["indicator"]["id"]==key
                out[r["countryiso3code"]][r["date"]].append(r["value"])
            print(key,meta["updated"],sum(r["value"] is not None for r in entries))
    Path("lib/world7.json").write_text(json.dumps(dict(data=out,sources=sources),separators=(",",":"))+"\n")
