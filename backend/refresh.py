"""Stage a new WDI snapshot separately. Never alters released data."""
import json
from datetime import date
from pathlib import Path
import urllib.request
from backend.market import IDS,CODES

def stage():
    directory=Path(".tmp/market")
    directory.mkdir(parents=True,exist_ok=True)
    end=max(2025,date.today().year-1)
    for key in IDS:
        url=f"https://api.worldbank.org/v2/country/{';'.join(CODES)}/indicator/{key}?format=json&per_page=500&date=2000:{end}"
        with urllib.request.urlopen(url,timeout=40) as response:
            data=response.read(1000001)
        if len(data)>1000000:
            raise ValueError("Oversize response")
        meta,rows=json.loads(data)
        expected={(c,str(y)) for c in CODES for y in range(2000,end+1)}
        if len(rows)!=len(expected) or {(r["countryiso3code"],r["date"]) for r in rows}!=expected:
            raise ValueError("Unexpected coverage")
        if any(r["indicator"]["id"]!=key for r in rows):
            raise ValueError("Source mismatch")
        (directory/(key+".json")).write_bytes(data)
        print(key,meta["lastupdated"],"staged for review")

if __name__=="__main__":
    stage()
