"""Seasonal-climatology baseline: the mean of the training stream samples in each calendar month,
repeated every year (an empty month is interpolated from its neighbours). It uses no rain, flow or ages.

As a script, adds the baseline (tag 'seasonal_clim') to existing run_sas_real.py results:
usage: python3 code/sas/climatology.py RESULTS_DIR [...]
"""
import json, os, sys
import numpy as np


def climatology(time, Cobs, train):
    """time (T,) datetime64, Cobs (T, R) with NaN gaps, train (T,) mask. Returns the prediction (T, R)."""
    mo = time.astype("datetime64[M]").astype(int) % 12
    out = np.zeros_like(Cobs)
    for r in range(Cobs.shape[1]):
        ok = train & np.isfinite(Cobs[:, r])
        have = [k for k in range(12) if (ok & (mo == k)).any()]
        mm = np.interp(np.arange(12), have, [Cobs[ok & (mo == k), r].mean() for k in have], period=12)
        out[:, r] = mm[mo]
    return out


def baseline_fit(time, Cobs, masks, names):
    C = climatology(time, Cobs, masks["train"])
    def nse(m, r):
        m = m & np.isfinite(Cobs[:, r]); o = Cobs[m, r]
        return float(1 - ((C[m, r] - o) ** 2).sum() / ((o - o.mean()) ** 2).sum())
    P = ("train", "val", "test")
    sk = {p: {t: nse(masks[p], r) for r, t in enumerate(names)} for p in P}
    ns = {p: {t: int((masks[p] & np.isfinite(Cobs[:, r])).sum()) for r, t in enumerate(names)} for p in P}
    return dict(tag="seasonal_clim", train_loss=sum(1 - v for v in sk["train"].values()), nit=0, seconds=0.0,
                stop="monthly means of the training samples", skill=sk, n_samples=ns, omega={}), C


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from sligo_dataset import load_sligo
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
    for d in sys.argv[1:]:
        p = os.path.join(d, "results.json"); r = json.load(open(p))
        if any(f["tag"] == "seasonal_clim" for f in r["fits"]):
            print(d, "already has it"); continue
        if r["args"]["tracer_split"]:
            print(d, "skipped: own tracer split"); continue
        path = os.path.join(root, "data", os.path.basename(r["args"]["data"]))
        z = np.load(path); D = load_sligo(path)
        names = r["args"]["tracers"].split(",")
        col = [list(z["tracers"]).index(t) for t in names] if "tracers" in z.files else list(range(len(names)))
        Cobs = np.asarray(z["CQ"], float).reshape(len(D["P"]), -1)[:, col]
        f, _ = baseline_fit(D["time"].astype("datetime64[D]"), Cobs, D["masks"], names)
        ref = next(x for x in r["fits"] if x["tag"] == "uniform_W0")
        assert f["n_samples"] == ref["n_samples"], (d, f["n_samples"], ref["n_samples"])
        r["fits"].append(f)
        json.dump(r, open(p + ".tmp", "w"), indent=1); os.replace(p + ".tmp", p)
        print(d, {k: {t: round(v, 3) for t, v in s.items()} for k, s in f["skill"].items()}, f["n_samples"])
