"""Cache a historical, gridded weather example for each simulation window."""
import json
from urllib.parse import urlencode
from urllib.request import urlopen
from pathlib import Path
from backend.geo6 import CITY

def snapshot(code):
    lon, lat = CITY[code]
    url = "https://power.larc.nasa.gov/api/temporal/daily/point?" + urlencode(dict(
        parameters="T2M_MAX,PRECTOTCORR", community="AG", longitude=lon,
        latitude=lat, start="20240416", end="20240416", format="JSON"))
    data = json.load(urlopen(url, timeout=30))
    p = data["properties"]["parameter"]
    heat, rain = (p[k]["20240416"] for k in ("T2M_MAX", "PRECTOTCORR"))
    if not (-10 < heat < 65 and 0 <= rain < 1000):
        raise ValueError(code)
    return dict(heat=heat, rain=rain, url=url)

if __name__ == "__main__":
    results = {key: snapshot(key) for key in CITY}
    Path("lib/weather85.json").write_text(json.dumps(results, indent=2) + "\n")
