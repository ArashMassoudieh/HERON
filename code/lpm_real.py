"""Lumped parameter benchmarks (one box, fixed gamma transit time distribution) on the data of a run_sas_real.py run.

  C(t) = sum_s w(t, s) P(s) C_P(s) / sum_s w(t, s) P(s),   w = gamma probability of the age interval of day s,
rain-volume weighted. 'steady': ages in calendar time. 'flow': ages in flow-corrected time, cumulative simulated Q
divided by its mean, so water moves faster in wet periods. Cl rain is scaled by f and d18O shifted by eps, as in the SAS
fits; both enter linearly and are solved exactly for each (shape, mean). Same samples, split and loss (sum of 1 - NSE).

usage (repository root): python3 code/lpm_real.py OUTDIR --like RUNDIR [--starts 4]
"""
import argparse, json, os, sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammainc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sligo_dataset import load_sligo
ap = argparse.ArgumentParser(); ap.add_argument("outdir"); ap.add_argument("--like", required=True); ap.add_argument("--starts", type=int, default=4)
A = ap.parse_args(); os.makedirs(A.outdir, exist_ok=True)
a = json.load(open(f"{A.like}/results.json"))["args"]
z = np.load(a["data"]); data = load_sligo(a["data"]); t = data["time"].astype("datetime64[D]"); T = len(t); P = np.asarray(data["P"], float)
TR = a["tracers"].split(","); col = [list(z["tracers"]).index(x) for x in TR]
CP, Co = np.array(z["CP"], float)[:, col], np.array(z["CQ"], float)[:, col]
for r in range(len(TR)):
    bad = ~np.isfinite(CP[:, r]); ok = ~bad & (P > 0); CP[bad, r] = np.sum(CP[ok, r] * P[ok]) / np.sum(P[ok])
if a.get("tracer_periods"):
    per = {k: v.split(":") for k, v in (p.split("=") for p in a["tracer_periods"].split(","))}
else:
    s = a["tracer_split"].split(","); per = dict(train=s[:2], val=s[1:3], test=s[2:4])
M = {k: (t >= np.datetime64(x)) & (t < np.datetime64(y)) for k, (x, y) in per.items()}
Q = np.load(f"{a['outdir'] if os.path.exists(a['outdir']) else A.like}/predictions.npz")["Q"]
V = dict(steady=np.arange(T + 1, dtype=float), flow=np.r_[0, np.cumsum(Q)] / Q.mean())  # clock at day edges, in days
samp = np.flatnonzero(np.isfinite(Co).any(1) & (M["train"] | M["val"] | M["test"]))
iCl, iO = TR.index("Cl"), TR.index("d18O")
nse = lambda c, o: float(1 - ((c - o) ** 2).sum() / ((o - o.mean()) ** 2).sum())


def base(la, lm, clock, days):
    """rain-weighted mixtures (len(days), R) before f and eps"""
    sh, th = np.exp(la), np.exp(lm - la)
    out = np.empty((len(days), len(TR)))
    for i, n in enumerate(days):
        w = -np.diff(gammainc(sh, np.maximum(V[clock][n + 1] - V[clock][:n + 2], 0) / th)) * P[:n + 1]
        out[i] = w @ CP[:n + 1] / max(w.sum(), 1e-300)
    return out


def solve(C, days):
    m = M["train"][days]; k = m & np.isfinite(Co[days, iCl]); f = np.sum(C[k, iCl] * Co[days, iCl][k]) / np.sum(C[k, iCl] ** 2)
    k = m & np.isfinite(Co[days, iO]); return float(f), float(np.mean(Co[days, iO][k] - C[k, iO]))


def loss(x, clock, exp_):
    la, lm = (0.0, x[0]) if exp_ else x
    C = base(la, lm, clock, tr); f, e = solve(C, tr); L = 0
    for r, (g, h) in {iCl: (f, 0.0), iO: (1.0, e)}.items():
        k = np.isfinite(Co[tr, r]); L += 1 - nse(g * C[k, r] + h, Co[tr, r][k])
    return L


tr = samp[M["train"][samp]]
rng = np.random.default_rng(42); fits, preds = [], {}
for clock in ("steady", "flow"):
    for exp_ in (False, True):
        for k in range(A.starts):
            x0 = np.r_[[] if exp_ else rng.uniform(np.log(0.2), np.log(3)), rng.uniform(np.log(60), np.log(1500))]
            bd = ([] if exp_ else [(np.log(0.05), np.log(20))]) + [(np.log(5), np.log(20000))]
            r = minimize(loss, x0, args=(clock, exp_), method="Nelder-Mead", bounds=bd, options=dict(xatol=1e-5, fatol=1e-9, maxiter=2000))
            la, lm = (0.0, r.x[0]) if exp_ else r.x
            C = base(la, lm, clock, samp); f, e = solve(C[M["train"][samp]], tr); C[:, iCl] *= f; C[:, iO] += e
            sk = {p: {x: nse(C[q, j], Co[samp, j][q]) for j, x in enumerate(TR) for q in [M[p][samp] & np.isfinite(Co[samp, j])]} for p in ("train", "val", "test")}
            sh, th = np.exp(la), np.exp(lm - la)
            tag = f"lpm_{'exp' if exp_ else 'gamma'}_{clock}_{k + 1}"
            fits.append(dict(tag=tag, train_loss=float(r.fun), nit=int(r.nit), stop=str(r.message), skill=sk, shape=float(sh), mean_days=float(np.exp(lm)),
                             input_factor=f, offset=e, n_params=3 if exp_ else 4, fyw90=float(gammainc(sh, 90 / th))))
            print(f"{tag:22s} loss {r.fun:.4f} shape {sh:.3f} mean {np.exp(lm):.0f} d f {f:.2f} eps {e:.2f} Fyw90 {fits[-1]['fyw90']:.2f}", {p: {x: round(v, 2) for x, v in d.items()} for p, d in sk.items()}, flush=True)
json.dump(dict(args=dict(vars(A), data=a["data"], tracers=a["tracers"], tracer_split=a["tracer_split"], tracer_periods=a.get("tracer_periods", "")), label_base=1, fits=fits), open(f"{A.outdir}/results.json", "w"), indent=1)
