"""E1b of the HERON-SAS synthetic test: passive storage and a partial chloride
partition factor for ET. The flow is known (daily means of the true fluxes).

Truth: as in E1 (truth.py), plus passive storage W0 = (60, 400) mm in the soil and
groundwater reservoirs (a mixing volume no flux law sees; Benettin et al. 2015), and
ET carrying away 20 % of the chloride it meets (kappa_ET,Cl = 0.2).

Fits (daily steps, daily bins, trained on years 5-11, validated 12-14, tested 15-17):
  full_i   learned SAS on every flux + W0 (both reservoirs) + kappa_ET,Cl, several starts
  noW0     learned SAS + kappa_ET,Cl, with W0 fixed at 0 (what E1's model would do)
  family   the true parametric families + W0 + kappa_ET,Cl, as a reference
W0 is fitted in units of 100 mm, bounded to [0, 20]; kappa in [0, 1].

usage: python3 run_sas_e1b.py OUTDIR [--starts 2] [--maxiter 300]
"""
import argparse, json, os, time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize

from sas.ages import AgeModel, LEARNED, UNIFORM, tracer_loss, nse
from sas.truth import make_dataset, kappa, structure, TRUE_SAS, true_omega

W0_TRUE, CLET_TRUE, WSC = np.array([60.0, 400.0]), 0.2, 100.0
ap = argparse.ArgumentParser()
ap.add_argument("outdir")
ap.add_argument("--starts", type=int, default=2)
ap.add_argument("--maxiter", type=int, default=300)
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
    d = make_dataset(W0=W0_TRUE, cl_et=CLET_TRUE)
    np.savez(cache, **{k: v for k, v in d.items() if k not in ("structure", "Ssub", "Fsub")})
    print(f"truth generated in {time.time() - t0:.0f}s", flush=True)
st = structure(False)
E = len(st.edges)
iET = [j for j, e in enumerate(st.edges) if e.label() == "ET(R0)"][0]
P, S, F, CP, c0, Cobs, masks = d["P"], d["S"], d["F"], d["CP"], d["c0"], d["Cobs"], d["masks"]
b = np.array([1.0, 0.0])
Tfit = int(np.flatnonzero(masks["train"]).max()) + 1
sl = slice(0, Tfit)
TRUE_KINDS = [TRUE_SAS[e.label()][0] for e in st.edges]


def model(variant):
    kinds = TRUE_KINDS if variant == "family" else [LEARNED] * E
    return AgeModel(st, kinds, kappa(st), K=args.K, h=1.0, H=args.H)


def unpack(x, variant, am):
    n = am.n_params
    par = x[:n]
    W0 = np.zeros(2) if variant == "noW0" else x[n:n + 2] * WSC
    kap = kappa(st, x[-1])
    return par, W0, kap


def fun(x, variant):
    am = model(variant)
    par, W0, kap = unpack(x, variant, am)
    fw = am.forward(par, P[sl], b, S[:Tfit + 1], F[sl], CP[sl], c0, store=True, W0=W0, kappa=kap)
    L, gC = tracer_loss(fw["C"], Cobs[sl], masks["train"][sl])
    if not np.isfinite(L):
        return 1e3, np.zeros_like(x)
    g, _, kb, gW = am.adjoint(par, P[sl], b, S[:Tfit + 1], F[sl], fw, gC, W0=W0, full=True)
    parts = [g] + ([] if variant == "noW0" else [gW * WSC]) + [np.array([kb[iET, 1]])]
    return L, np.concatenate(parts)


def job(a):
    variant, x0 = a
    am = model(variant)
    bounds = [(None, None)] * am.n_params + ([] if variant == "noW0" else [(0, 20)] * 2) + [(0, 1)]
    t0 = time.time()
    r = minimize(fun, x0, args=(variant,), jac=True, method="L-BFGS-B", bounds=bounds,
                 options=dict(maxiter=args.maxiter, ftol=1e-12, gtol=1e-9))
    return r.x, float(r.fun), int(r.nit), time.time() - t0, str(r.message)


def evaluate(variant, x):
    am = model(variant)
    par, W0, kap = unpack(x, variant, am)
    C = am.forward(par, P, b, S, F, CP, c0, W0=W0, kappa=kap)["C"]
    sk = {nm: {tr: float(nse(C[masks[nm], r], Cobs[masks[nm], r])) for r, tr in enumerate(("d18O", "Cl"))}
          for nm in ("train", "val", "test")}
    u = np.linspace(0, 1, 401)
    l1 = {e.label(): float(np.trapezoid(np.abs(am.omega(par, j, u) - true_omega(e.label(), u)), u))
          for j, e in enumerate(st.edges)}
    return C, sk, l1, W0, float(x[-1])


rng = np.random.default_rng(args.seed)
mL = model("full")
jobs = [("full", np.concatenate([mL.init_params(rng), [1.0, 1.0], [0.5]])) for _ in range(args.starts)]
jobs += [("noW0", np.concatenate([mL.init_params(rng), [0.5]])),
         ("family", np.concatenate([np.zeros(E), [1.0, 1.0], [0.5]]))]
t0 = time.time()
with Pool(args.procs) as pool:
    res = pool.map(job, jobs)
print(f"fits done in {time.time() - t0:.0f}s", flush=True)
out = dict(args=vars(args), W0_true=W0_TRUE.tolist(), cl_et_true=CLET_TRUE, edges=[e.label() for e in st.edges], fits=[])
preds = {}
for i, ((variant, _), (x, L, nit, dt, msg)) in enumerate(zip(jobs, res)):
    C, sk, l1, W0, ke = evaluate(variant, x)
    tag = f"full_{i}" if variant == "full" else variant
    out["fits"].append(dict(tag=tag, train_loss=L, nit=nit, seconds=dt, stop=msg, skill=sk, omega_L1=l1,
                            W0=W0.tolist(), cl_et=ke, params=x.tolist()))
    preds[tag] = C
    print(tag, f"loss {L:.4f} nit {nit} {dt:.0f}s ({msg}) W0 {np.round(W0, 1).tolist()} kET {ke:.3f}",
          json.dumps(sk), json.dumps({k: round(v, 3) for k, v in l1.items()}), flush=True)
au = AgeModel(st, [UNIFORM] * E, kappa(st), K=args.K)
Cu = au.forward(np.zeros(0), P, b, S, F, CP, c0)["C"]
out["uniform_noW0_k0"] = {nm: {tr: float(nse(Cu[masks[nm], r], Cobs[masks[nm], r])) for r, tr in enumerate(("d18O", "Cl"))}
                          for nm in ("train", "val", "test")}
json.dump(out, open(os.path.join(args.outdir, "results.json"), "w"), indent=1)
np.savez(os.path.join(args.outdir, "predictions.npz"), **preds)
print("uniform (no W0, kappa 0)", json.dumps(out["uniform_noW0_k0"]))
