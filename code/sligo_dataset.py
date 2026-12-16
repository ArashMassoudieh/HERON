"""Load the hourly Sligo Creek arrays and the HydroPINN split
(spin-up before 2015, train 2015-2016, validation 2017, test 2018)."""
import numpy as np


def load_sligo(path):
    z = np.load(path)
    t = z["time"].astype("datetime64[s]")
    yr = t.astype("datetime64[Y]").astype(int) + 1970
    Q = z["Q"]
    ok = np.isfinite(Q)
    masks = {"spinup": yr < 2015, "train": ok & (yr >= 2015) & (yr <= 2016),
             "val": ok & (yr == 2017), "test": ok & (yr == 2018)}
    Qobs = np.where(ok, Q, 0.0)
    return dict(P=z["P"], PET=z["PET"], Q=Qobs, Qobs=Qobs, masks=masks, time=t,
                spinup_repeats=0, period=8760, area_km2=float(z["area_km2"]))
