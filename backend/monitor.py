"""Compare the frozen releases against staged public data. Never promote a revision."""
import json
from pathlib import Path
from backend.refresh import stage
from backend.coverage import stage as fetch_reach
from backend.market import IDS


def changes(before, after):
    return [{"key":key,"was":before.get(key),"now":after.get(key)}
            for key in sorted(set(before)|set(after)) if key not in before or key not in after or before.get(key)!=after.get(key)]


def compare():
    snapshot=json.loads(Path("lib/market.json").read_text())
    old={(c,int(y),k):row[i] for c,series in snapshot["panel"].items()
         for y,row in series.items() for i,k in enumerate(IDS)}
    new={}
    for k in IDS:
        _,rows=json.loads(Path(".tmp/market",k+".json").read_text())
        for row in rows:
            new[row["countryiso3code"],int(row["date"]),k]=row["value"]
    def reach(path):
        return {tuple(r[:3]):r[3:] for r in json.loads(Path(path).read_text())["rows"]}
    return dict(market=changes(old,new),network=changes(reach("lib/coverage.json"),reach(".tmp/coverage-release.json")))


if __name__=="__main__":
    stage()
    fetch_reach()
    diff=compare()
    Path(".tmp/revisions.json").write_text(json.dumps(diff,indent=2))
    print({k:len(v) for k,v in diff.items()})
    if any(diff.values()):
        raise SystemExit("Source changes require review")
