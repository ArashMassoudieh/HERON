"""Stage 2 of a real-data HERON-SAS benchmark: fit storage selection functions and
passive storage to stream tracer samples, with the flow held at a fitted HERON model.

Stage 1 (the flow) is run_basin.py on the same data file; this script loads the
selected structure and parameters from its models.json, runs the flow once, and
fits only the tracer part on the training years (same masks as the flow fit).

Fits (daily steps, daily age bins, older water lumped in the last bin):
  learned_W0_i  learned SAS on every flux + passive storage W0 per reservoir, several starts
  learned       learned SAS, W0 = 0
  uniform_W0    well-mixed reservoirs + W0 (the classic lumped-mixing benchmark)
  uniform       well-mixed reservoirs, W0 = 0 (no tracer parameters at all)
Tracers: every column of CQ in the data file; kappa = 1 for all fluxes (the tracer
moves with the water) except where --kappa-et-fit names a tracer whose fraction
carried by ET is fitted (chloride). Isotope fractionation by evaporation is ignored.

usage: python3 run_sas_real.py OUTDIR --data DATA.npz --flow FLOWDIR [--starts 3]
       [--tracers d18O] [--kappa-et-fit Cl]
"""
import argparse, json, os, sys, time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resnet.model import ReservoirNet, Structure, Edge, Config, INT, ET
from resnet.store import load_results
from sligo_dataset import load_sligo
from sas.ages import AgeModel, LEARNED, UNIFORM, tracer_loss, nse

ap = argparse.ArgumentParser()
ap.add_argument("outdir")
ap.add_argument("--data", required=True)
ap.add_argument("--flow", required=True, help="run_basin.py output folder (models.json)")
ap.add_argument("--model", default="final", help="which model in models.json: 'final' or a key such as M2")
ap.add_argument("--tracers", default="d18O", help="comma-separated names of the CQ columns")
ap.add_argument("--kappa-et-fit", default="", help="tracer whose ET partition factor is fitted")
ap.add_argument("--input-factor-fit", default="", help="tracer whose rain concentrations are scaled by a fitted "
                "factor f (chloride: dry and cloud deposition that rain samples miss)")
ap.add_argument("--offset-fit", default="", help="tracer (moving with the water everywhere) whose rain input is "
                "shifted by a fitted constant eps, e.g. evaporative enrichment of delta18O; the initial store is then "
                "the rain-weighted mean + eps, so the stream shifts by exactly eps")
ap.add_argument("--tracer-split", default="", help="dates a,b,c,d: tracer train [a,b), validation [b,c), test [c,d); "
                "default: the flow split in the data file")
ap.add_argument("--starts", type=int, default=3)
ap.add_argument("--maxiter", type=int, default=400)
ap.add_argument("--K", type=int, default=366)
ap.add_argument("--H", type=int, default=4)
ap.add_argument("--wscale", type=float, default=100.0, help="W0 is fitted in these units (mm)")
ap.add_argument("--wmax", type=float, default=50.0, help="upper bound on W0 in --wscale units")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--procs", type=int, default=4)
args = ap.parse_args()
os.makedirs(args.outdir, exist_ok=True)
TR = args.tracers.split(",")
if "tracers" in np.load(args.data).files:
    TCOL = [list(np.load(args.data)["tracers"]).index(t) for t in TR]
else:
    TCOL = list(range(len(TR)))
R = len(TR)

# ---- data and the fixed flow
z = np.load(args.data)
data = load_sligo(args.data)
masks = data["masks"]
CP = np.asarray(z["CP"], float).reshape(len(data["P"]), -1)[:, TCOL]
Cobs = np.asarray(z["CQ"], float).reshape(len(data["P"]), -1)[:, TCOL]
if args.tracer_split:
    tt = data["time"].astype("datetime64[D]")
    a, b_, c, d = (np.datetime64(x) for x in args.tracer_split.split(","))
    masks = {"spinup": tt < a, "train": (tt >= a) & (tt < b_), "val": (tt >= b_) & (tt < c), "test": (tt >= c) & (tt < d)}
for r in range(R):  # rain concentration on days without a sample: the rain-weighted mean (no effect when P = 0)
    bad = ~np.isfinite(CP[:, r])
    ok = ~bad & (data["P"] > 0)
    CP[bad, r] = np.sum(CP[ok, r] * data["P"][ok]) / np.sum(data["P"][ok])

res = load_results(args.flow)
fm = res["final"] if args.model == "final" else res["models"][args.model]
st0, theta = fm["structure"], fm["theta"]
cfg = Config(scheme="implicit", substeps=res["args"]["substeps"], s_ref=res["args"]["s_ref"],
             q_ref=res["args"]["q_ref"], objective=res["args"]["objective"])
net = ReservoirNet(st0, cfg)
Qsim, S0, F = net.predict(theta, data["P"], data["PET"])
b0, _ = net.rain_b(theta)

# ages need internal edges from lower to higher index: renumber the reservoirs in topological order
order, left = [], set(range(st0.n_res))
while left:
    free = [i for i in sorted(left) if not any(e.kind == INT and e.dst == i and e.src in left and e.src != i for e in st0.edges)]
    if not free:
        sys.exit("the flow structure has a cycle of internal edges; the age solver needs an acyclic network")
    order.append(free[0]); left.remove(free[0])
new = {old: k for k, old in enumerate(order)}
st = Structure(st0.n_res, tuple(Edge(new[e.src], e.kind, new[e.dst] if e.kind == INT else e.dst) for e in st0.edges),
               tuple(new[i] for i in st0.rain_to))
S = S0[:, order]
b = b0[order]
N, E = st.n_res, len(st.edges)
iET = [j for j, e in enumerate(st.edges) if e.kind == ET]
KF = TR.index(args.kappa_et_fit) if args.kappa_et_fit else None
FI = TR.index(args.input_factor_fit) if args.input_factor_fit else None
FO = TR.index(args.offset_fit) if args.offset_fit else None
qnse = {nm: float(nse(Qsim[m], data["Qobs"][m])) for nm, m in masks.items() if nm != "spinup"}
print("flow model:", st.describe(), " NSE", json.dumps({k: round(v, 3) for k, v in qnse.items()}), flush=True)

T = len(data["P"])
Tfit = int(np.flatnonzero(masks["train"]).max()) + 1
sl = slice(0, Tfit)
first = np.flatnonzero(np.isfinite(Cobs[:, 0]))[:10]
c0 = np.repeat(np.nanmean(Cobs[first], axis=0)[:, None], N, axis=1)  # initial store = early stream samples
if FO is not None:  # with an offset the initial store is the rain-weighted mean (+ eps), not early stream samples
    okp = np.isfinite(CP[:, FO]) & (data["P"] > 0)
    c0[FO] = np.sum(CP[okp, FO] * data["P"][okp]) / np.sum(data["P"][okp])
NX = (KF is not None) + (FI is not None) + (FO is not None)  # trailing scalars in x: [kappa_ET] [factor] [offset]


def kappa_of(k_et):
    kap = np.ones((E, R))
    if KF is not None:
        kap[iET, KF] = k_et
    return kap


def model(variant):
    kinds = [LEARNED] * E if variant.startswith("learned") else [UNIFORM] * E
    return AgeModel(st, kinds, kappa_of(1.0), K=args.K, h=1.0, H=args.H)


def unpack(x, variant, am):
    n = am.n_params
    par = x[:n]
    W0 = x[n:n + N] * args.wscale if variant.endswith("W0") else np.zeros(N)
    k_et = x[n + (N if variant.endswith("W0") else 0)] if KF is not None else 1.0
    j = n + (N if variant.endswith("W0") else 0) + (KF is not None)
    f = x[j] if FI is not None else 1.0
    eps = x[-1] if FO is not None else 0.0
    return par, W0, kappa_of(k_et), f, eps


def scaled(CPx, f):
    if FI is None:
        return CPx
    C = CPx.copy()
    C[:, FI] *= f
    return C


def fun(x, variant):
    am = model(variant)
    par, W0, kap, f, eps = unpack(x, variant, am)
    fw = am.forward(par, data["P"][sl], b, S[:Tfit + 1], F[sl], scaled(CP[sl], f), c0, store=True, W0=W0, kappa=kap)
    if FO is not None:
        fw["C"][:, FO] += eps
    L, gC = tracer_loss(fw["C"], Cobs[sl], masks["train"][sl])
    if not np.isfinite(L):
        return 1e3, np.zeros_like(x)
    g, _, kb, gW = am.adjoint(par, data["P"][sl], b, S[:Tfit + 1], F[sl], fw, gC, W0=W0, full=True)
    parts = [g] + ([gW * args.wscale] if variant.endswith("W0") else [])
    if KF is not None:
        parts.append(np.array([kb[iET, KF].sum()]))
    if FI is not None:  # the outlet concentration is linear in (rain concentration, initial concentration)
        CPr = np.zeros_like(CP[sl]); CPr[:, FI] = CP[sl, FI]
        dC = am.forward(par, data["P"][sl], b, S[:Tfit + 1], F[sl], CPr, np.zeros_like(c0), W0=W0, kappa=kap)["C"]
        parts.append(np.array([np.sum(gC[:, FI] * dC[:, FI])]))
    if FO is not None:
        parts.append(np.array([np.sum(gC[:, FO])]))
    return L, np.concatenate(parts)


def job(a):
    variant, x0 = a
    am = model(variant)
    bounds = [(None, None)] * am.n_params + ([(0, args.wmax)] * N if variant.endswith("W0") else [])
    bounds += [(0, 1)] if KF is not None else []
    bounds += [(0.5, 3.0)] if FI is not None else []
    bounds += [(-3.0, 3.0)] if FO is not None else []
    t0 = time.time()
    if not len(x0):
        return x0, fun(x0, variant)[0], 0, 0.0, "no parameters"
    r = minimize(fun, x0, args=(variant,), jac=True, method="L-BFGS-B", bounds=bounds,
                 options=dict(maxiter=args.maxiter, ftol=1e-12, gtol=1e-9))
    return r.x, float(r.fun), int(r.nit), time.time() - t0, str(r.message)


def evaluate(variant, x):
    am = model(variant)
    par, W0, kap, f, eps = unpack(x, variant, am)
    C = am.forward(par, data["P"], b, S, F, scaled(CP, f), c0, W0=W0, kappa=kap)["C"]
    if FO is not None:
        C[:, FO] += eps
    sk = {nm: {tr: float(nse(C[masks[nm], r], Cobs[masks[nm], r])) for r, tr in enumerate(TR)}
          for nm in ("train", "val", "test")}
    ns = {nm: {tr: int(np.isfinite(Cobs[masks[nm], r]).sum()) for r, tr in enumerate(TR)} for nm in ("train", "val", "test")}
    u = np.linspace(0, 1, 101)
    om = {e.label(): am.omega(par, j, u).tolist() for j, e in enumerate(st.edges)}
    return C, sk, ns, W0, om


RATIO = 1.0
if FI is not None:  # start f at the mass-balance value over the training period: rain input / stream export
    m = masks["train"] & np.isfinite(data["Qobs"])
    RATIO = float(np.sum(CP[m, FI] * data["P"][m]) / (np.nanmean(Cobs[masks["train"], FI]) * np.sum(data["Qobs"][m])))
    print("training-period chloride balance, rain input / stream export:", round(RATIO, 3), flush=True)
rng = np.random.default_rng(args.seed)
mL, mU = model("learned"), model("uniform")
kx = ([0.5] if KF is not None else []) + ([1.0 / RATIO] if FI is not None else []) + ([0.0] if FO is not None else [])
w0 = [1.0] * N
jobs = [("learned_W0", np.concatenate([mL.init_params(rng), w0, kx])) for _ in range(args.starts)]
jobs += [("learned", np.concatenate([mL.init_params(rng), kx])),
         ("uniform_W0", np.concatenate([w0, kx])),
         ("uniform", np.array(kx))]
t0 = time.time()
with Pool(min(args.procs, len(jobs))) as pool:
    out_jobs = pool.map(job, jobs)
print(f"fits done in {time.time() - t0:.0f}s", flush=True)
out = dict(args=vars(args), flow_model=st.describe(), flow_nse=qnse, reservoir_order=order, b=b.tolist(),
           edges=[e.label() for e in st.edges], c0=c0[:, 0].tolist(), fits=[])
preds = dict(time=data["time"].astype("datetime64[D]").astype(str), Cobs=Cobs, CP=CP, Q=Qsim, Qobs=data["Qobs"])
n_lw = 0
for (variant, _), (x, L, nit, dt, msg) in zip(jobs, out_jobs):
    C, sk, ns, W0, om = evaluate(variant, x)
    tag = variant
    if variant == "learned_W0":
        tag = f"learned_W0_{n_lw}"; n_lw += 1
    _, _, kap_e, f_in, eps = unpack(x, variant, model(variant))
    eps = float(eps) if FO is not None else None
    k_et = float(kap_e[iET[0], KF]) if KF is not None else None
    f_in = float(f_in) if FI is not None else None
    out["fits"].append(dict(tag=tag, train_loss=L, nit=nit, seconds=dt, stop=msg, skill=sk, n_samples=ns,
                            W0=W0.tolist(), kappa_et=k_et, input_factor=f_in, offset=eps, omega=om, params=x.tolist()))
    preds[tag] = C
    print(f"{tag:14s} loss {L:.4f} nit {nit:4d} {dt:5.0f}s W0 {np.round(W0, 0).tolist()} k_et {k_et} f {f_in} eps {eps}",
          json.dumps({nm: {tr: round(v, 3) for tr, v in d.items()} for nm, d in sk.items()}), flush=True)
out["n_samples"] = ns
json.dump(out, open(os.path.join(args.outdir, "results.json"), "w"), indent=1)
np.savez(os.path.join(args.outdir, "predictions.npz"), **preds)
print(f"done in {time.time() - t0:.0f}s")
