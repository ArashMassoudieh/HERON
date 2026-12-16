"""Build hourly basin-mean forcing and discharge for USGS 01650800 (Sligo Creek
near Takoma Park, 16.74 km2) from the Sligo Creek OHQ model's processed inputs.

  rain : AORC hourly precipitation per sub-catchment, area-weighted over the
         15 sub-catchments upstream of the gage (mm/h)
  PET  : gridMET daily reference ET (ETo) per sub-catchment, area-weighted,
         spread evenly over the 24 hours of the day (mm/h)
  Q    : USGS instantaneous discharge (cfs), hourly mean, converted to runoff
         depth with the delineated area (mm/h); hours with no data are NaN

usage: python3 sligo_data.py SLIGO_DIR OUT.npz
"""
import sys
import numpy as np
import pandas as pd

root, out = sys.argv[1], sys.argv[2]
att = pd.read_csv(f"{root}/gis/subcatchment_attributes.csv")
ds = dict(zip(att.sc_id, att.ds_id))
gage_sc = int(att.loc[att.control == "01650800", "sc_id"].iloc[0])


def drains_to(sc, target):
    while sc != 0:
        if sc == target:
            return True
        sc = ds[sc]
    return False


up = [int(s) for s in att.sc_id if drains_to(int(s), gage_sc)]
area = att.set_index("sc_id").loc[up, "area_km2"]
A_km2 = float(area.sum())
w = area / area.sum()
print(f"gage sub-catchment {gage_sc}; {len(up)} upstream sub-catchments; area {A_km2:.4f} km2")

P = pd.read_csv(f"{root}/model/forcing/precip_hourly_mm.csv", index_col=0, parse_dates=True)
P = (P[[str(s) for s in up]] * w.values).sum(axis=1)
E = pd.read_csv(f"{root}/model/forcing/eto_daily_mm.csv", index_col=0, parse_dates=True)
E = (E[[str(s) for s in up]] * w.values).sum(axis=1)

idx = pd.date_range("2012-10-01 00:00", "2018-12-31 23:00", freq="h")
P = P.reindex(idx).fillna(0.0)
E = E.reindex(pd.date_range(E.index.min(), E.index.max(), freq="D")).interpolate()
PET = (E.reindex(idx.normalize()).values / 24.0)
q = pd.read_csv(f"{root}/data/raw/usgs/01650800_00060_cont.csv", usecols=["time", "value"])
q["time"] = pd.to_datetime(q["time"], utc=True).dt.tz_localize(None)
q = q.set_index("time")["value"].resample("h").mean()
Q = (q.reindex(idx) * 0.0283168466 * 3600.0 / (A_km2 * 1e6) * 1000.0).values

np.savez_compressed(out, time=idx.values.astype("datetime64[s]").astype(np.int64), P=P.values, PET=PET, Q=Q,
                    area_km2=A_km2)
yr = idx.year
for y in range(2013, 2019):
    m = yr == y
    print(y, f"P {P.values[m].sum():.0f} mm, PET {PET[m].sum():.0f} mm, Q {np.nansum(Q[m]):.0f} mm, "
             f"Q missing {np.isnan(Q[m]).mean()*100:.1f}%")
