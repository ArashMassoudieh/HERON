"""E1 of the HERON-SAS synthetic test: the flow is known (daily means of the
true fluxes), and only the SAS functions are learned from the two stream
tracers (delta18O and chloride).

Fits, all at daily steps with daily age bins (one year of bins plus a lumped
older bin), trained on years 5-11, validated on 12-14, tested on 15-17:
  learned : a monotone-network SAS (g(u)/g(1), H units) on every flux, several starts
  family  : the true parametric family on every flux (one parameter each), as a reference

usage: python3 run_sas_e1.py OUTDIR [--starts 4] [--maxiter 400] [--K 366] [--H 4]
"""
import argparse, json, os, time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize

from sas.ages import AgeModel, LEARNED, POWER, YOUNG, tracer_loss, nse
from sas.truth import make_dataset, kappa

ap = argparse.ArgumentParser()
ap.add_argument("outdir")
ap.add_argument("--starts", type=int, default=4)
ap.add_argument("--maxiter", type=int, default=400)
ap.add_argument("--K", type=int, default=366)
ap.add_argument("--H", type=int, default=4)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--procs", type=int, default=4)
args = ap.parse_args()
os.makedirs(args.outdir, exist_ok=True)

cache = os.path.join(args.outdir, "data.npz")
if os.path.exists(cache):
    z = np.load(cache, allow_pickle=True)
    d = {k: z[k] for k in z.files}
    d["masks"] = d["masks"].item()
else:
    t0 = time.time()
    d = make_dataset()
    np.savez(cache, **{k: v for k, v in d.items() if k not in ("structure", "k_true", "Ssub", "Fsub")})
    print(f"truth generated in {time.time() - t0:.0f}s", flush=True)
from sas.truth import structure, TRUE_SAS, true_omega
st = structure(False)
kap = kappa(st)
P, S, F, CP, c0, Cobs, masks = d["P"], d["S"], d["F"], d["CP"], d["c0"], d["Cobs"], d["masks"]
b = np.array([1.0, 0.0])
T = len(P)
Tfit = int(np.flatnonzero(masks["train"]).max()) + 1   # simulate only up to the end of training while fitting
sl = slice(0, Tfit)


FAMILY = "family"
TRUE_KINDS = [TRUE_SAS[e.label()][0] for e in st.edges]


def model(kind):
    kinds = TRUE_KINDS if kind == FAMILY else [kind] * len(st.edges)
    return AgeModel(st, kinds, kap, K=args.K, h=1.0, H=args.H)


def fun(par, kind):
    am = model(kind)
    fw = am.forward(par, P[sl], b, S[:Tfit + 1], F[sl], CP[sl], c0, store=True)
    L, gC = tracer_loss(fw["C"], Cobs[sl], masks["train"][sl])
    if not np.isfinite(L):          # e.g. a line-search trial with overflowing weights: reject the step
        return 1e3, np.zeros_like(par)
    return L, am.adjoint(par, P[sl], b, S[:Tfit + 1], F[sl], fw, gC)


def job(a):
    kind, par0 = a
    t0 = time.time()
    r = minimize(fun, par0, args=(kind,), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=args.maxiter, ftol=1e-12, gtol=1e-9))
    return r.x, float(r.fun), int(r.nit), time.time() - t0, str(r.message)


def evaluate(kind, par):
    am = model(kind)
    C = am.forward(par, P, b, S, F, CP, c0)["C"]
    out = {}
    for name in ("train", "val", "test"):
        m = masks[name]
        out[name] = {tr: float(nse(C[m, r], Cobs[m, r])) for r, tr in enumerate(("d18O", "Cl"))}
    u = np.linspace(0, 1, 401)
    l1 = {e.label(): float(np.trapezoid(np.abs(am.omega(par, j, u) - true_omega(e.label(), u)), u))
          for j, e in enumerate(st.edges)}
    return C, out, l1


rng = np.random.default_rng(args.seed)
mL = model(LEARNED)
jobs = [(LEARNED, mL.init_params(rng)) for _ in range(args.starts)] + [(FAMILY, np.zeros(len(st.edges)))]
t0 = time.time()
with Pool(args.procs) as pool:
    res = pool.map(job, jobs)
print(f"fits done in {time.time() - t0:.0f}s", flush=True)

results = dict(args=vars(args), true_sas={k: dict(kind=int(v[0]), k=v[1]) for k, v in TRUE_SAS.items()}, edges=[e.label() for e in st.edges], fits=[])
preds = {}
best = None
for i, ((kind, _), (x, L, nit, dt, msg)) in enumerate(zip(jobs, res)):
    C, sk, l1 = evaluate(kind, x)
    tag = FAMILY if kind == FAMILY else f"learned_{i}"
    row = dict(tag=tag, train_loss=L, nit=nit, seconds=dt, stop=msg, skill=sk, omega_L1=l1, params=x.tolist())
    if kind == FAMILY:
        row["k"] = dict(zip(results["edges"], np.exp(x).tolist()))
    else:
        if best is None or L < best[1]:
            best = (tag, L)
    results["fits"].append(row)
    preds[tag] = C
    print(tag, f"loss {L:.4f} nit {nit} {dt:.0f}s ({msg})", json.dumps(sk), json.dumps(l1), flush=True)
results["best_learned"] = best[0]
# uniform SAS everywhere (well-mixed reservoirs) as the null reference
from sas.ages import UNIFORM
au = AgeModel(st, [UNIFORM] * len(st.edges), kap, K=args.K)
Cu = au.forward(np.zeros(0), P, b, S, F, CP, c0)["C"]
results["uniform"] = {name: {tr: float(nse(Cu[masks[name], r], Cobs[masks[name], r])) for r, tr in enumerate(("d18O", "Cl"))}
                      for name in ("train", "val", "test")}
preds["uniform"] = Cu
json.dump(results, open(os.path.join(args.outdir, "results.json"), "w"), indent=1)
np.savez(os.path.join(args.outdir, "predictions.npz"), **preds)
print("uniform", json.dumps(results["uniform"]))
