"""Table 1 of the AWR paper: mean annual P, PET and Q (mm/yr) over the hours of 2015-2018 with observed discharge, and Q/P for each watershed.
Usage (from the repository root): python3 code/figures/basin_table.py"""
import numpy as np

FILES = [("Sligo Creek", "data/sligo_hourly.npz"), ("Cattail Creek", "contrast/data/usgs01591400_hourly.npz"),
         ("Little River", "contrast/data/usgs11481200_hourly.npz")]
for name, f in FILES:
    d = np.load(f)
    t = d["time"].astype("datetime64[s]")
    m = (t >= np.datetime64("2015-01-01")) & (t < np.datetime64("2019-01-01"))
    m &= ~np.isnan(d["Q"])                                  # hours with observed discharge only
    P, E, Q = (d[k][m].mean() * 24 * 365 for k in ("P", "PET", "Q"))   # mean mm/h -> mm/yr
    print(f"{name:14s} area {float(d['area_km2']):6.1f} km2  P {P:5.0f}  PET {E:5.0f}  Q {Q:5.0f}  Q/P {Q / P:.2f}")
