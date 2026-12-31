"""Build a local, queryable audit from the frozen annual panel with stdlib only."""
import json
from pathlib import Path
from statistics import median
import sqlite3

ROOT = Path(__file__).resolve().parents[1]


def audit(target):
    snapshot = json.loads((ROOT/"lib/market.json").read_text())
    with sqlite3.connect(target) as db:
        db.execute("CREATE TABLE IF NOT EXISTS observations(country TEXT, year INTEGER, indicator TEXT, value REAL, vintage TEXT, PRIMARY KEY(country,year,indicator,vintage))")
        db.execute("CREATE TABLE IF NOT EXISTS review(country TEXT, year INTEGER, indicator TEXT, reason TEXT, vintage TEXT, PRIMARY KEY(country,year,indicator,vintage))")
        for c,rows in snapshot["panel"].items():
            for k,source in enumerate(snapshot["sources"]):
                key=source["id"]
                vintage=source["updated"]
                changes=[]
                previous=None
                for year,row in sorted(rows.items()):
                    v=row[k]
                    reason=None
                    if v is None:
                        reason="missing"
                    elif previous and previous>0:
                        change=v/previous-1
                        if len(changes)>=5:
                            window=changes[-5:]
                            center=median(window)
                            mad=median(abs(x-center) for x in window)
                            if abs(change-center)>max(.10,3*1.4826*mad):
                                reason="unusual growth"
                        changes.append(change)
                    db.execute("INSERT OR REPLACE INTO observations VALUES(?,?,?,?,?)",(c,year,key,v,vintage))
                    db.execute("DELETE FROM review WHERE country=? AND year=? AND indicator=? AND vintage=?",(c,year,key,vintage))
                    if reason:
                        db.execute("INSERT INTO review VALUES(?,?,?,?,?)",(c,year,key,reason,vintage))
                    previous=v
        return db.execute("SELECT reason, count(*) FROM review GROUP BY reason").fetchall()


if __name__=="__main__":
    folder=ROOT/".tmp"
    folder.mkdir(exist_ok=True)
    print(audit(folder/"gcc.sqlite"))
