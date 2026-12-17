"""Hourly basin-mean forcing and discharge for a small USGS-gaged basin, in the
same form as ../data/sligo_hourly.npz (for run_synthetic.py --data).

  basin: NLDI upstream basin of the gage (data/basin_<site>.geojson)
  rain : NOAA AORC v1.1 1 km hourly APCP, mean over cells whose centre lies in
         the basin (mm/h, hour ending at the time stamp, UTC)
  PET  : gridMET daily ASCE grass reference ET, mean over the basin's cells,
         spread evenly over the 24 h of the day (mm/h)
  Q    : USGS instantaneous discharge (cfs), hourly mean in UTC, as runoff depth
         over the NLDI basin area (mm/h); hours with no data are NaN

usage: ~/.venvs/rockcreek/bin/python fetch_basin.py SITE OUTDIR [START END]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import xarray as xr
import s3fs
import requests
from io import StringIO
from shapely.geometry import Point

site, outdir = sys.argv[1], Path(sys.argv[2])
start, end = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ("2012-10-01", "2018-12-31")
outdir.mkdir(parents=True, exist_ok=True)
cache = outdir / f"cache_{site}"
cache.mkdir(exist_ok=True)

bfile = outdir / f"basin_{site}.geojson"
if not bfile.exists():
    r = requests.get(f"https://api.water.usgs.gov/nldi/linked-data/nwissite/USGS-{site}/basin?simplified=false", timeout=120)
    r.raise_for_status()
    bfile.write_text(r.text)
basin = gpd.read_file(bfile).to_crs(4326)
A_km2 = float(basin.to_crs(5070).area.sum() / 1e6)
poly = basin.union_all() if hasattr(basin, "union_all") else basin.unary_union
b = basin.total_bounds
print(f"{site}: basin {A_km2:.2f} km2, bbox {b}")


def inside_mask(lat, lon):
    LON, LAT = np.meshgrid(lon, lat)
    m = np.array([poly.contains(Point(x, y)) for x, y in zip(LON.ravel(), LAT.ravel())]).reshape(LAT.shape)
    return m


# ---------------- AORC
idx = pd.date_range(f"{start} 00:00", f"{end} 23:00", freq="h")
fs = s3fs.S3FileSystem(anon=True)
Pser = []
for y in range(idx[0].year, idx[-1].year + 1):
    f = cache / f"aorc_P_{y}.csv"
    if not f.exists():
        t0 = time.time()
        ds = xr.open_zarr(s3fs.S3Map(f"noaa-nws-aorc-v1-1-1km/{y}.zarr", s3=fs), consolidated=True)
        sub = ds["APCP_surface"].sel(latitude=slice(b[1] - 0.01, b[3] + 0.01), longitude=slice(b[0] - 0.01, b[2] + 0.01))
        m = inside_mask(sub.latitude.values, sub.longitude.values)
        print(f"  AORC {y}: grid {m.shape}, {m.sum()} cells in basin", flush=True)
        parts = []
        for mo in range(1, 13):
            a = f"{y}-{mo:02d}-01"
            e = (pd.Timestamp(a) + pd.offsets.MonthBegin(1) - pd.Timedelta(hours=1)).strftime("%Y-%m-%dT%H")
            arr = sub.sel(time=slice(a, e)).load()
            v = arr.values[:, m].mean(axis=1)
            parts.append(pd.Series(v, index=pd.to_datetime(arr.time.values)))
        s = pd.concat(parts)
        s.to_csv(f, header=["P"])
        print(f"  AORC {y}: {s.sum():.0f} mm, {time.time() - t0:.0f} s", flush=True)
    Pser.append(pd.read_csv(f, index_col=0, parse_dates=True)["P"])
P = pd.concat(Pser).reindex(idx).fillna(0.0)

# ---------------- gridMET ETo
f = cache / "gridmet_eto.csv"
if not f.exists():
    import pygridmet
    ds = pygridmet.get_bygeom(tuple(basin.buffer(0.03).total_bounds), (start, end), variables=["pet"])
    var = [v for v in ds.data_vars][0]
    lat = ds["y"].values if "y" in ds.coords else ds["lat"].values
    lon = ds["x"].values if "x" in ds.coords else ds["lon"].values
    m = inside_mask(lat, lon)
    if m.sum() == 0:
        m[np.unravel_index(np.argmin((np.meshgrid(lon, lat)[0] - poly.centroid.x) ** 2 + (np.meshgrid(lon, lat)[1] - poly.centroid.y) ** 2), m.shape)] = True
    v = ds[var].values[:, m].mean(axis=1)
    pd.Series(v, index=pd.to_datetime(ds.time.values).normalize()).to_csv(f, header=["ETo"])
    print(f"  gridMET {var}: {m.sum()} cells in basin")
E = pd.read_csv(f, index_col=0, parse_dates=True)["ETo"]
E = E.reindex(pd.date_range(E.index.min(), E.index.max(), freq="D")).interpolate()
PET = E.reindex(idx.normalize()).values / 24.0

# ---------------- USGS IV discharge
f = cache / "usgs_iv_00060.csv"
if not f.exists():
    rows = []
    for y in range(idx[0].year, idx[-1].year + 1):
        a, e = max(f"{y}-01-01", start), min(f"{y}-12-31", end)
        url = (f"https://waterservices.usgs.gov/nwis/iv/?format=rdb&sites={site}&parameterCd=00060"
               f"&startDT={a}T00:00Z&endDT={e}T23:59Z")
        for k in range(4):
            try:
                r = requests.get(url, timeout=300); r.raise_for_status(); break
            except Exception as ex:
                print("   retry", ex); time.sleep(10 * (k + 1))
        lines = [l for l in r.text.splitlines() if not l.startswith("#")]
        d = pd.read_csv(StringIO("\n".join([lines[0]] + lines[2:])), sep="\t", dtype=str)
        vcol = [c for c in d.columns if c.endswith("_00060")][0]
        tz = {"EST": -5, "EDT": -4, "PST": -8, "PDT": -7, "CST": -6, "CDT": -5, "MST": -7, "MDT": -6}
        t = pd.to_datetime(d["datetime"]) - pd.to_timedelta(d["tz_cd"].map(tz), unit="h")
        rows.append(pd.DataFrame({"time": t, "value": pd.to_numeric(d[vcol], errors="coerce")}))
        print(f"  USGS {y}: {len(d)} values", flush=True)
    pd.concat(rows).to_csv(f, index=False)
q = pd.read_csv(f, parse_dates=["time"]).set_index("time")["value"]
q = q[~q.index.duplicated()].resample("h").mean()
Q = (q.reindex(idx) * 0.0283168466 * 3600.0 / (A_km2 * 1e6) * 1000.0).values

out = outdir / f"usgs{site}_hourly.npz"
np.savez_compressed(out, time=idx.values.astype("datetime64[s]").astype(np.int64), P=P.values, PET=PET, Q=Q,
                    area_km2=A_km2)
print("wrote", out)
for y in range(idx[0].year, idx[-1].year + 1):
    mm = idx.year == y
    print(y, f"P {P.values[mm].sum():.0f} mm, PET {PET[mm].sum():.0f} mm, Q {np.nansum(Q[mm]):.0f} mm, "
             f"runoff ratio {np.nansum(Q[mm]) / max(P.values[mm].sum(), 1):.2f}, Q missing {np.isnan(Q[mm]).mean()*100:.1f}%")
