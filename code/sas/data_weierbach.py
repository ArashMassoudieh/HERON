"""Build daily HERON-SAS inputs for the Weierbach Experimental Catchment (Luxembourg).

Sources (Zenodo 10.5281/zenodo.4537700, Pfister et al.; download the xlsx files into RAW):
  Weierbach_stream discharge_2009-2019.xlsx   SW1 outlet, 15 min, m3/s
  Weierbach_rainfall_Holtz_2009-2019.xlsx     R-Holtz rain gauge, 15 min, mm
  Weierbach_OH_rainfall_2009-2019_v2.xlsx     bulk rain d18O (R1), sample date = end of the collection period
  Weierbach_OH_streamwater_2009-2019_v2.xlsx  stream d18O grab samples (sheet 'streamwater', SW1)
PET: FAO-56 reference ET (ERA5, Open-Meteo archive) at 49.827 N, 5.796 E, in om.json in RAW.
Catchment area 0.45 km2.

Each bulk rain sample is assigned to every day of its collection period (previous sample date + 1
to sample date); rain days before the first sample take the first value. Days with missing
discharge are NaN in Q.

usage: python3 -m sas.data_weierbach RAW OUT.npz
"""
import json, sys
import numpy as np
import openpyxl

AREA_KM2 = 0.45
START, END = np.datetime64("2009-12-05", "D"), np.datetime64("2019-12-31", "D")


def _rows(path, sheet=None, skip_to_header=True):
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb[sheet] if sheet else wb.worksheets[0]
    rows = list(ws.iter_rows(values_only=True))
    if skip_to_header:
        h = next(i for i, r in enumerate(rows) if r and r[0] in ("date", "site_number"))
        return rows[h], rows[h + 1:]
    return rows[0], rows[1:]


def _daily_sum(path, scale, stuck=False):
    _, rows = _rows(path)
    good = [r for r in rows if r[0] is not None and isinstance(r[1], (int, float))]   # 'no data' cells dropped
    t = np.array([np.datetime64(r[0], "m") for r in good])
    v = np.array([float(r[1]) for r in good]) * scale
    d = t.astype("datetime64[D]")
    days = np.arange(START, END + np.timedelta64(1, 'D'))
    idx = ((d - START).astype(int))
    ok = (idx >= 0) & (idx < len(days))
    tot = np.bincount(idx[ok], weights=v[ok], minlength=len(days))
    cnt = np.bincount(idx[ok], minlength=len(days))
    if stuck:  # a gauge stuck on one nonzero value for 2 h or more (8 records): drop the whole day
        same = np.r_[False, (v[1:] == v[:-1]) & (v[1:] > 0)]
        run = np.zeros(len(v), int)
        for i in range(1, len(v)):
            run[i] = run[i - 1] + 1 if same[i] else 0
        badd = np.unique(idx[(run >= 7) & ok])
        cnt[badd] = 0
    return days, tot, cnt


def build(raw, out):
    days = np.arange(START, END + np.timedelta64(1, 'D'))
    T = len(days)
    # discharge: m3/s every 15 min -> daily mean -> mm/d
    _, qsum, qcnt = _daily_sum(f"{raw}/Weierbach_stream discharge_2009-2019.xlsx", 1.0)
    Q = np.where(qcnt >= 80, qsum / np.maximum(qcnt, 1) * 86400 / (AREA_KM2 * 1e6) * 1000, np.nan)
    # rain: 15-min mm -> daily sum; days with no record, or with a stuck gauge, -> NaN (no rain in the model)
    _, P, pcnt = _daily_sum(f"{raw}/Weierbach_rainfall_Holtz_2009-2019.xlsx", 1.0, stuck=True)
    P = np.where(pcnt >= 80, P, np.nan)
    # PET
    om = json.load(open(f"{raw}/om.json"))["daily"]
    ot = np.array(om["time"], dtype="datetime64[D]")
    pet = dict(zip(ot, om["et0_fao_evapotranspiration"]))
    PET = np.array([pet.get(d, np.nan) for d in days], float)
    # rain d18O (bulk)
    _, rows = _rows(f"{raw}/Weierbach_OH_rainfall_2009-2019_v2.xlsx")
    rs = sorted((np.datetime64(r[3], "D"), float(r[4])) for r in rows if r[3] is not None and r[4] is not None)
    CP = np.full(T, np.nan)
    prev = START - np.timedelta64(1, 'D')
    for d, v in rs:
        a, b = max(prev + np.timedelta64(1, 'D'), START), min(d, END)
        if b >= a:
            CP[(a - START).astype(int):(b - START).astype(int) + 1] = v
        prev = d
    first = np.flatnonzero(np.isfinite(CP))[0]
    CP[:first] = CP[first]
    last = np.flatnonzero(np.isfinite(CP))[-1]
    CP[last + 1:] = np.nan
    # throughfall d18O: mean of the three stands per sampling date, each sample assigned to the days since
    # the previous throughfall sample; before the first sample (April 2012) the open-rain value is kept
    _, rows = _rows(f"{raw}/Weierbach_OH_throughfall_2010-2019_v2.xlsx")
    tf = {}
    for r in rows:
        if r[3] is not None and isinstance(r[4], (int, float)):
            tf.setdefault(np.datetime64(r[3], "D"), []).append(float(r[4]))
    CP_tf = CP.copy()
    prev = None
    for d in sorted(tf):
        a = prev + np.timedelta64(1, 'D') if prev is not None else d - np.timedelta64(13, 'D')
        a, b = max(a, START), min(d, END)
        if b >= a:
            CP_tf[(a - START).astype(int):(b - START).astype(int) + 1] = np.mean(tf[d])
        prev = d
    # stream d18O at SW1
    _, rows = _rows(f"{raw}/Weierbach_OH_streamwater_2009-2019_v2.xlsx", "streamwater")
    CQ = np.full(T, np.nan)
    for r in rows:
        if r[1] == "SW1" and r[3] is not None and r[4] is not None:
            i = (np.datetime64(r[3], "D") - START).astype(int)
            if 0 <= i < T:
                CQ[i] = float(r[4]) if np.isnan(CQ[i]) else 0.5 * (CQ[i] + float(r[4]))
    np.savez(out, time=days.astype("datetime64[s]").astype(np.int64), P=P, PET=PET, Q=Q, CP=np.stack([CP, CP_tf], 1), CQ=np.stack([CQ, CQ], 1), tracers=np.array(['d18O', 'd18O_tf']),
             area_km2=AREA_KM2, n_rain_samples=len(rs), split=np.array([2011, 2016, 2018, 2020]), period=365)
    return dict(days=T, P_mm_yr=float(np.nansum(P) / T * 365), PET_mm_yr=float(np.nanmean(PET) * 365),
                Q_mm_yr=float(np.nanmean(Q) * 365), Q_missing_days=int(np.isnan(Q).sum()), P_missing_days=int(np.isnan(P).sum()),
                rain_samples=len(rs), rain_d18O_covered_days=int(np.isfinite(CP).sum()),
                stream_samples=int(np.isfinite(CQ).sum()),
                rain_d18O_mean=float(np.nanmean(CP)), throughfall_days=int(np.sum(CP_tf != CP)), stream_d18O_mean=float(np.nanmean(CQ)),
                stream_d18O_std=float(np.nanstd(CQ)), rain_d18O_std=float(np.nanstd(CP)))


if __name__ == "__main__":
    print(json.dumps(build(sys.argv[1], sys.argv[2]), indent=1))
