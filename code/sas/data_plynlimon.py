"""Daily input file for the Lower Hafren, Plynlimon (mid-Wales, 3.58 km2): flow, rain,
reference ET, and weekly chloride and delta18O in rain and stream.

Sources (download them first):
  flow and rain: Robinson, Kirchner, Fry & Cooper (2025), hourly gap-filled AWS and flow,
    UKCEH EIDC, doi:10.5285/a815235d-6ae1-4e5a-b5cd-138455607cd1 (aws_flow_hourly_gf.csv;
    Lower_Hafren_runoff and Carreg_combined_precipitation, both mm per hour)
  tracers: Kirchner, Neal et al., EnviDat "water-isotopes-plynlimon"
    (plynlimon_isotopes_and_chloride_weekly_2004_2009.txt; sites CR = Carreg Wen rain,
    LHF = Lower Hafren stream; quality-controlled columns, not the raw-data-archive ones)
  reference ET: FAO-56 Penman-Monteith from the Carreg Wen AWS in the same file

Weekly bulk rain samples are assigned to every day since the previous rain sample;
stream grab samples to their sampling day. Flow years: spin-up 1995, train 1996-2002,
validate 2003-2004, test 2005 to March 2009 (the tracer record).

usage: python3 -m sas.data_plynlimon FLOW_CSV TRACER_TXT OUT.npz
"""
import sys

import numpy as np
import pandas as pd

START, END = "1995-01-01", "2009-03-31"
AREA_KM2 = 3.58


def et0_pm(flow_csv):
    """FAO-56 Penman-Monteith reference ET (mm/d) from the Carreg Wen AWS (575 m): daily mean
    net radiation, air temperature, vapour pressure deficit and wind speed; soil heat flux 0.
    Days with no AWS data are filled with the day-of-year mean."""
    c = ["Carreg_combined_" + x for x in ("net_radiation", "air_temperature", "vapour_pressure_deficit", "wind_speed")]
    h = pd.read_csv(flow_csv, usecols=["date_time"] + c, na_values=["NA"])
    h.index = pd.to_datetime(h.date_time.str[:19]) - pd.Timedelta(1, "h")
    d = h[c].resample("D").mean()
    Rn, T, D, u = (d[x] for x in c)
    Rn = Rn * 0.0864                      # W/m2 -> MJ/m2/d
    D = D.clip(lower=0.0)
    es = 0.6108 * np.exp(17.27 * T / (T + 237.3))
    delta = 4098 * es / (T + 237.3) ** 2
    gam = 0.000665 * 101.3 * ((293 - 0.0065 * 575) / 293) ** 5.26
    et = (0.408 * delta * Rn + gam * 900 / (T + 273) * u * D) / (delta + gam * (1 + 0.34 * u))
    et = et.clip(lower=0.0)
    clim = et.groupby(et.index.dayofyear).mean()
    return et.fillna(pd.Series(clim.reindex(et.index.dayofyear).values, index=et.index))


def main(flow_csv, tracer_txt, out):
    days = pd.date_range(START, END, freq="D")
    h = pd.read_csv(flow_csv, usecols=["date_time", "Lower_Hafren_runoff", "Carreg_combined_precipitation"],
                    na_values=["NA"])
    # date_time marks the end of the hour: shift back so each hour falls on the day it belongs to
    h.index = pd.to_datetime(h.date_time.str[:19]) - pd.Timedelta(1, "h")
    g = h[["Lower_Hafren_runoff", "Carreg_combined_precipitation"]].resample("D")
    n = g.count()
    tot = g.sum()
    Q = tot["Lower_Hafren_runoff"].where(n["Lower_Hafren_runoff"] >= 20).reindex(days)
    Q = Q * 24.0 / n["Lower_Hafren_runoff"].reindex(days).clip(lower=1)  # scale to a full day
    P = tot["Carreg_combined_precipitation"].where(n["Carreg_combined_precipitation"] >= 20).reindex(days)
    PET = et0_pm(flow_csv).reindex(days)

    w = pd.read_csv(tracer_txt, sep="\t", low_memory=False)
    w["t"] = pd.to_datetime(w["Date_Time yyyy.mm.dd HH:MM"], format="%Y.%m.%d %H:%M")
    for c in ("Cl mg/l", "delta_18O"):
        w[c] = pd.to_numeric(w[c], errors="coerce")
    names = ("Cl", "d18O")
    CP = np.full((len(days), 2), np.nan)
    CQ = np.full((len(days), 2), np.nan)
    rain = w[w.Site == "CR"].sort_values("t")
    prev = None
    for _, r in rain.iterrows():
        d1 = r.t.normalize()
        d0 = (prev + pd.Timedelta(1, "D")) if prev is not None else d1 - pd.Timedelta(6, "D")
        sel = (days >= d0) & (days <= d1)
        for k, c in enumerate(("Cl mg/l", "delta_18O")):
            if np.isfinite(r[c]):
                CP[sel, k] = r[c]
        prev = d1
    st = w[w.Site == "LHF"]
    for _, r in st.iterrows():
        i = days.get_indexer([r.t.normalize()])[0]
        if i >= 0:
            for k, c in enumerate(("Cl mg/l", "delta_18O")):
                if np.isfinite(r[c]):
                    CQ[i, k] = r[c]
    np.savez(out, time=days.values.astype("datetime64[s]"), P=P.values, PET=PET.values, Q=Q.values,
             CP=CP, CQ=CQ, tracers=np.array(names), area_km2=AREA_KM2,
             split=np.array([1996, 2003, 2005, 2010]), period=365)
    yrs = days.year
    print(f"{len(days)} days; P {np.nanmean(P) * 365.25:.0f} mm/yr, PET {np.nanmean(PET) * 365.25:.0f}, "
          f"Q {np.nanmean(Q) * 365.25:.0f}; Q missing {np.isnan(Q).sum()}, P missing {np.isnan(P).sum()}")
    m = yrs >= 2005
    for k, nm in enumerate(names):
        ok = np.isfinite(CP[:, k]) & m
        pw = np.nansum(CP[ok, k] * P.values[ok]) / np.nansum(P.values[ok])
        print(f"{nm}: rain days with a value {ok.sum()}, rain-weighted mean {pw:.3f}; stream samples "
              f"{np.isfinite(CQ[:, k]).sum()}, mean {np.nanmean(CQ[:, k]):.3f}, std {np.nanstd(CQ[:, k]):.3f}")
    okQ = m & np.isfinite(Q.values) & np.isfinite(P.values)
    print("2005-09 Cl balance: rain Cl x P / (stream Cl x Q) =",
          round(float(np.nansum(np.where(np.isfinite(CP[:, 0]), CP[:, 0], np.nan)[okQ] * P.values[okQ]) /
                      (np.nanmean(CQ[m, 0]) * np.nansum(Q.values[okQ]))), 3))


if __name__ == "__main__":
    main(*sys.argv[1:4])
