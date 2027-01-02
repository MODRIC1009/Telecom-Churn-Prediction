"""Summarise public georasters on a 24 by 24 grid near six Gulf cities."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import json
import numpy as np
from PIL import Image

CITY={"ARE":(55.27,25.20),"SAU":(46.71,24.71),"OMN":(58.43,23.58),
      "QAT":(51.53,25.28),"BHR":(50.58,26.22),"KWT":(47.98,29.37)}
CACHE=Path(".tmp/raster")
PANEL=json.loads(Path("lib/market.json").read_bytes())["panel"]
N=24


def read(name,url):
    path=CACHE/name
    if not path.exists():
        data=urlopen(url,timeout=60).read()
        path.write_bytes(data)
    return Image.open(path)


def city(code):
    lon,lat=CITY[code]
    # Approx. 3 km squares, north up
    dx=.027/np.cos(np.deg2rad(lat))
    west,north=lon-12*dx,lat+12*.027
    y,x=np.indices((N,N))
    X,Y=west+(x+.5)*dx,north-(y+.5)*.027
    U=(X+180)/360*128
    V=(1-np.arcsinh(np.tan(np.deg2rad(Y)))/np.pi)*64
    values=[]
    for kind in ["elevation","light"]:
        z=np.zeros_like(X)
        for i,j in sorted(set(zip(U.astype(int).flat,V.astype(int).flat))):
            url=(f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/7/{i}/{j}.png" if kind=="elevation" else
                 f"https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/VIIRS_CityLights_2012/default/GoogleMapsCompatible_Level8/7/{j}/{i}.jpg")
            # Cache separately to avoid concurrent writes by adjacent cities.
            im=np.asarray(read(f"{code}-{kind}-{i}-{j}",url),dtype=float)
            mask=(np.floor(U)==i)&(np.floor(V)==j)
            rgb=im[((V[mask]-j)*256).astype(int),((U[mask]-i)*256).astype(int),:3]
            z[mask]=rgb@np.array([256,1,1/256])-32768 if kind=="elevation" else rgb.mean(axis=1)
        values.append(z)
    for year in [2010,2020]:
        f=f"{code.lower()}_ppp_{year}_1km_Aggregated.tif"
        raster=read(f,f"https://data.worldpop.org/GIS/Population/Global_2000_2020_1km/{year}/{code}/{f}")
        a,b=raster.tag_v2[33550][:2]
        u,v=raster.tag_v2[33922][3:5]
        cols=(u+(np.arange(raster.width)+.5)*a-west)/dx
        rows=(north-v+(np.arange(raster.height)+.5)*b)/.027
        ix=np.flatnonzero((cols>=0)&(cols<N))
        iy=np.flatnonzero((rows>=0)&(rows<N))
        # Preserve the relative weights while matching the dashboard national series.
        grid=np.maximum(0,np.asarray(raster,dtype=float))
        population=PANEL[code][str(year)][4]
        if not population or not np.isfinite(grid.sum()) or grid.sum()<=0:
            raise ValueError("Invalid population weights")
        arr=grid[np.ix_(iy,ix)]*(population/grid.sum())
        z=np.zeros_like(X)
        np.add.at(z,(rows[iy,None].astype(int),cols[ix].astype(int)),np.maximum(0,arr))
        # Largest remainders preserve the rounded window sum.
        base=np.floor(z)
        extra=int(round(z.sum())-base.sum())
        base.flat[np.argsort(-(z-base).ravel(),kind="stable")[:extra]]+=1
        values.append(base)
    print(code,[round(a.max()) for a in values],flush=True)
    return np.stack(values,axis=-1).round().astype(int).reshape(-1,4).tolist()


if __name__=="__main__":
    CACHE.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(3) as pool:
        results=dict(zip(CITY,pool.map(city,CITY)))
    Path("lib/geo6.json").write_text(json.dumps(results,separators=(",",":"))+"\n")
