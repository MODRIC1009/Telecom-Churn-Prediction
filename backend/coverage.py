"""Validate and compact the ITU population reach series from UN SDG 9.c.1."""
import hashlib
import json
from pathlib import Path
import re
import urllib.request

CODES = {"48":"BHR","414":"KWT","512":"OMN","634":"QAT","682":"SAU","784":"ARE"}
URL="https://unstats.un.org/SDGAPI/v1/sdg/Indicator/Data?indicator=9.c.1&"+"".join(f"areaCode={c}&" for c in CODES)+"pageSize=2000"


def compact(blob):
    payload=json.loads(blob)
    if payload["totalPages"]!=1 or payload["totalElements"]!=len(payload["data"]):
        raise ValueError("Pagination requires review")
    rows=[]
    seen=set()
    for r in payload["data"]:
        code=CODES[r["geoAreaCode"]]
        match=re.fullmatch(r"IT_MOB_([2345])GNTWK",r["series"])
        if not match or r["attributes"]["Units"]!="PERCENT" or not r["source"] or r["indicator"]!=["9.c.1"]:
            raise ValueError("Indicator definition changed")
        key=(code,r["timePeriodStart"],int(match.group(1)))
        v=float(r["value"])
        if key in seen or not 0<=v<=100 or not 1990<=key[1]<=2030:
            raise ValueError("Duplicate or invalid coverage")
        seen.add(key)
        rows.append([*key,v,r["source"].strip(),r["attributes"]["Nature"],r["footnotes"]])
    if {r[0] for r in rows}!=set(CODES.values()):
        raise ValueError("Missing market")
    return dict(url=URL,source="ITU and national authorities via UN SDG 9.c.1",licence="CC BY-NC-SA 3.0 IGO",sha256=hashlib.sha256(blob).hexdigest(),rows=sorted(rows))


def stage():
    with urllib.request.urlopen(URL,timeout=45) as r:
        raw=r.read(3000001)
    if len(raw)>3000000:
        raise ValueError("Oversize response")
    out=Path(".tmp/coverage-release.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(compact(raw),indent=2))


if __name__=="__main__":
    stage()

