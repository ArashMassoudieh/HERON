"""Load the hourly Sligo Creek arrays and the HydroPINN split
(spin-up before 2015, train 2015-2016, validation 2017, test 2018)."""
import numpy as np


def load_sligo(path):
    """Also loads other basins: an optional 'split' array in the file gives the first train,
    first validation and first test year and the year after the test period, and 'period'
    the number of steps per year (default: the Sligo split, hourly)."""
    z = np.load(path)
    t = z["time"].astype("datetime64[s]")
    yr = t.astype("datetime64[Y]").astype(int) + 1970
    a, b, c, d = (int(x) for x in z["split"]) if "split" in z.files else (2015, 2017, 2018, 2019)
    Q = z["Q"]
    ok = np.isfinite(Q)
    masks = {"spinup": yr < a, "train": ok & (yr >= a) & (yr < b),
             "val": ok & (yr >= b) & (yr < c), "test": ok & (yr >= c) & (yr < d)}
    Qobs = np.where(ok, Q, 0.0)
    P = np.nan_to_num(z["P"], nan=0.0)
    return dict(P=P, PET=z["PET"], Q=Qobs, Qobs=Qobs, masks=masks, time=t,
                spinup_repeats=0, period=int(z["period"]) if "period" in z.files else 8760,
                area_km2=float(z["area_km2"]))
