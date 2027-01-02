"""Fetch coarse cell observations only. Sources and share-alike terms in docs/V5.md."""
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

SQL = """SELECT mcc,net,radio,round(lat,2) AS y,round(lon,2) AS x,count(),toYear(max(updated))
FROM cell_towers WHERE mcc IN (420,422,424,426,427,419) AND lat BETWEEN 16 AND 33 AND lon BETWEEN 34 AND 61
GROUP BY mcc,net,radio,y,x ORDER BY mcc,net,radio,y,x FORMAT TSV"""


def fetch():
    url = "https://play.clickhouse.com/?" + urlencode(dict(user="play",query=SQL))
    with urlopen(url, timeout=110) as response:
        data = response.read()
    if len(data.splitlines()) < 100:
        raise ValueError("Incomplete cell export")
    Path(".tmp").mkdir(exist_ok=True)
    Path(".tmp/cells.tsv").write_bytes(data)
    print(len(data), data[:100])


if __name__ == "__main__":
    fetch()
