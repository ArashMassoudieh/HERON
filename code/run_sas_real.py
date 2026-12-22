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
import argparse, fcntl, json, os, sys, time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resnet.model import ReservoirNet, Structure, Edge, Config, INT, ET, flux_g
from resnet.store import load_results
from sligo_dataset import load_sligo
from sas.climatology import baseline_fit
from sas.ages import AgeModel, LEARNED, UNIFORM, POWER, GAMMA, tracer_loss, nse

ap = argparse.ArgumentParser()
ap.add_argument("outdir")
ap.add_argument("--data", required=True)
ap.add_argument("--flow", required=True, help="run_basin.py output folder (models.json)")
ap.add_argument("--model", default="final", help="which model in models.json: 'final' or a key such as M2")
ap.add_argument("--tracers", default="d18O", help="comma-separated names of the CQ columns")
ap.add_argument("--kappa-et-fit", default="", help="tracer whose ET partition factor is fitted")
ap.add_argument("--input-factor-fit", default="", help="tracer whose rain concentrations are scaled by a fitted "
                "factor f (chloride: dry and cloud deposition that rain samples miss)")
ap.add_argument("--offset-fit", default="", help="tracer or comma-separated tracers, one offset each (moving with the water everywhere) whose rain input is "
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
ap.add_argument("--smooth", type=float, default=0.0, help="LAM: adds LAM * sum over learned edges of the mean squared "
                "second difference of Omega(u) on a 51-point u grid; the reported train_loss excludes it")
ap.add_argument("--init-from", default="", help="results.json whose fit starts the first learned_W0 start (params, W0, "
                "kappa, f, eps); the remaining --starts are random")
ap.add_argument("--init-fit", default="", help="fit tag in --init-from; default: the best mean validation NSE among learned_W0 fits")
ap.add_argument("--restarts", type=int, default=0, help="after a failed line search, restart L-BFGS with fresh memory "
                "up to this many times (total iterations stay below --maxiter)")
ap.add_argument("--sas-family", default="learned", choices=["learned", "powerlaw", "gamma", "uniform"], help="SAS family of "
                "the multi-start fits: learned network, Om = u^k, gamma CDF of u (shape, scale), or well mixed (random W0, kappa, f, eps starts)")
ap.add_argument("--kappa-et-fix", type=float, default=None, help="hold the --kappa-et-fit tracer's ET factor at this value")
ap.add_argument("--input-factor-fix", default="", help="hold the --input-factor-fit factor: a number, or 'balance' for stream export / rain input")
ap.add_argument("--init-slots", default="", help="1-based starts replaced by the --init-fit tags (comma lists of equal length)")
ap.add_argument("--tracer-periods", default="", help="train=a:b,val=c:d,test=e:f with half-open dates, in any order; overrides --tracer-split")
ap.add_argument("--skip-no-w0", action="store_true", help="leave out the two fits without passive storage")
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
if args.tracer_periods:
    tt = data["time"].astype("datetime64[D]")
    masks = {}
    for part in args.tracer_periods.split(","):
        nm, ab = part.split("="); a, b_ = (np.datetime64(x) for x in ab.split(":"))
        masks[nm] = (tt >= a) & (tt < b_)
    masks["spinup"] = tt < min(tt[masks[nm]].min() for nm in ("train", "val", "test"))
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
FO = [TR.index(t) for t in args.offset_fit.split(",")] if args.offset_fit else None  # one offset per listed tracer
qnse = {nm: float(nse(Qsim[m], data["Qobs"][m])) for nm, m in masks.items() if nm != "spinup"}
print("flow model:", st.describe(), " NSE", json.dumps({k: round(v, 3) for k, v in qnse.items()}), flush=True)

T = len(data["P"])
Tfit = int(np.flatnonzero(masks["train"]).max()) + 1
sl = slice(0, Tfit)
first = np.flatnonzero(np.isfinite(Cobs[:, 0]))[:10]
c0 = np.repeat(np.nanmean(Cobs[first], axis=0)[:, None], N, axis=1)  # initial store = early stream samples
if FO is not None:  # with an offset the initial store is the rain-weighted mean (+ eps), not early stream samples
    for fo in FO:
        okp = np.isfinite(CP[:, fo]) & (data["P"] > 0)
        c0[fo] = np.sum(CP[okp, fo] * data["P"][okp]) / np.sum(data["P"][okp])
OFFB = {t: (-20.0, 20.0) if t.startswith("d2H") else (-3.0, 3.0) for t in TR}  # offset bounds, permil
NX = (KF is not None) + (FI is not None) + (len(FO) if FO is not None else 0)  # trailing scalars in x: [kappa_ET] [factor] [offsets]


def kappa_of(k_et):
    kap = np.ones((E, R))
    if KF is not None:
        kap[iET, KF] = k_et
    return kap


def model(variant):
    kinds = [{"learned": LEARNED, "powerlaw": POWER, "gamma": GAMMA, "uniform": UNIFORM}[variant.split("_")[0]]] * E
    return AgeModel(st, kinds, kappa_of(1.0), K=args.K, h=1.0, H=args.H)


def unpack(x, variant, am):
    n = am.n_params
    par = x[:n]
    W0 = x[n:n + N] * args.wscale if variant.endswith("W0") else np.zeros(N)
    k_et = x[n + (N if variant.endswith("W0") else 0)] if KF is not None else 1.0
    j = n + (N if variant.endswith("W0") else 0) + (KF is not None)
    f = x[j] if FI is not None else 1.0
    eps = x[-len(FO):] if FO is not None else 0.0
    return par, W0, kappa_of(k_et), f, eps


def scaled(CPx, f):
    if FI is None:
        return CPx
    C = CPx.copy()
    C[:, FI] *= f
    return C


U51 = np.linspace(0, 1, 51)


def smooth_penalty(par, am):
    """sum over learned edges of mean((second difference of Omega on U51)^2), and its gradient in par."""
    pen, g = 0.0, np.zeros(am.n_params)
    for e in range(E):
        if am.kinds[e] != LEARNED:
            continue
        o = am.poff[e]
        gu, _, gth = flux_g(par[o:o + am.npar_e[e]], U51, am.H)
        om = gu / gu[-1]
        dom = (gth - om[:, None] * gth[-1]) / gu[-1]
        d2 = np.diff(om, 2)
        pen += np.mean(d2 ** 2)
        g[o:o + am.npar_e[e]] = 2 * d2 @ np.diff(dom, 2, axis=0) / len(d2)
    return pen, g


def fun(x, variant):
    """data loss (sum over tracers of 1 - NSE) + args.smooth * penalty, and the gradient."""
    L, g = data_fun(x, variant)
    if args.smooth > 0 and variant.startswith("learned") and L < 1e3:
        am = model(variant)
        pen, gp = smooth_penalty(x[:am.n_params], am)
        L += args.smooth * pen
        g[:am.n_params] += args.smooth * gp
        if not (np.isfinite(L) and np.isfinite(g).all()):
            return 1e3, np.zeros_like(x)
    return L, g


def data_fun(x, variant):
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
        parts.append(gC[:, FO].sum(0))
    return L, np.concatenate(parts)


def slot():
    """With SAS_SLOTS=n, waits for one of n machine-wide slots, so that several runs share the cores."""
    n = int(os.environ.get("SAS_SLOTS", 0))
    while n:
        for i in range(n):
            fh = open(f"/tmp/sas_slot_{i}.lock", "w")
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fh
            except OSError:
                fh.close()
        time.sleep(5)


def job(a):
    lock = slot()
    r = job_(a[:2])
    if len(a) > 2:  # keep every finished start on disk
        np.save(os.path.join(args.outdir, f"start_{a[2]}_{a[0]}.npy"), r[0])
        print(f"   finished {a[2]} {a[0]}: train loss {r[1]:.4f}, {r[2]} iterations, {r[3]:.0f}s, {r[4]}", flush=True)
    if lock:
        lock.close()
    return r


def job_(a):
    variant, x0 = a
    am = model(variant)
    pb = {"powerlaw": [(-4.0, 4.0)], "gamma": [(-3.0, 4.0), (-5.0, 5.0)]}.get(variant.split("_")[0])
    bounds = (pb * E if pb else [(None, None)] * am.n_params) + ([(0, args.wmax)] * N if variant.endswith("W0") else [])
    bounds += [(0, 1) if args.kappa_et_fix is None else (args.kappa_et_fix,) * 2] if KF is not None else []
    bounds += [(0.5, 3.0) if F_FIX is None else (F_FIX,) * 2] if FI is not None else []
    bounds += [OFFB[TR[k]] for k in FO] if FO is not None else []
    t0 = time.time()
    if not len(x0):
        return x0, fun(x0, variant)[0], 0, 0.0, "no parameters"
    x, nit, n_re = x0, 0, 0
    best = [np.inf, np.array(x0, float)]

    def tracked(x, variant):  # remembers the best finite point: far-out parameters can overflow to NaN
        L, g = fun(x, variant)
        if L < best[0] and L < 1e3:
            best[:] = [L, x.copy()]
        return L, g

    while True:
        r = minimize(tracked, x, args=(variant,), jac=True, method="L-BFGS-B", bounds=bounds,
                     options=dict(maxiter=args.maxiter - nit, ftol=1e-12, gtol=1e-9))
        x, nit = best[1].copy(), nit + int(r.nit)
        failed = str(r.message).startswith("ABNORMAL") or not r.fun < 1e3
        if not failed or n_re >= args.restarts or r.nit == 0 or nit >= args.maxiter:
            break
        n_re += 1
    return x, float(data_fun(x, variant)[0]), nit, time.time() - t0, str(r.message) + (f" (after {n_re} restarts)" if n_re else "")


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
F_FIX = None if not args.input_factor_fix else 1.0 / RATIO if args.input_factor_fix == "balance" else float(args.input_factor_fix)
rng = np.random.default_rng(args.seed)
mL, mU = model("learned"), model("uniform")
K0 = 0.5 if args.kappa_et_fix is None else args.kappa_et_fix
kx = ([K0] if KF is not None else []) + ([F_FIX or 1.0 / RATIO] if FI is not None else []) + ([0.0] * len(FO) if FO is not None else [])
w0 = [1.0] * N
FAM = args.sas_family + "_W0"
mF = model(FAM)
if args.sas_family == "uniform":
    jobs = [(FAM, np.concatenate([w0, kx]))]
    for _ in range(args.starts - 1):
        jobs.append((FAM, np.concatenate([rng.uniform(1, 40, N), [rng.uniform(0, 1) if args.kappa_et_fix is None else K0] if KF is not None else [],
                                          [rng.uniform(1, 2.2) if F_FIX is None else F_FIX] if FI is not None else [],
                                          rng.normal(0, 0.3, len(FO)) if FO is not None else []])))
else:
    jobs = [(FAM, np.concatenate([mF.init_params(rng), w0, kx])) for _ in range(args.starts)]
x_noW0 = np.concatenate([mL.init_params(rng), kx])
if args.init_from:
    src = json.load(open(args.init_from))
    cand = [f for f in src["fits"] if (f["tag"] == args.init_fit if args.init_fit and not args.init_slots else f["tag"].startswith("learned_W0"))]
    tags = args.init_fit.split(",") if args.init_slots else []
    for tag_i, sl_i in zip(tags, args.init_slots.split(",")):
        fi = next(f for f in src["fits"] if f["tag"] == tag_i)
        assert len(fi["params"]) == len(jobs[int(sl_i) - 1][1]) and src["args"]["H"] == args.H and src["args"]["tracers"] == args.tracers
        jobs[int(sl_i) - 1] = (FAM, np.array(fi["params"], float))
        print(f"start {sl_i} continues {args.init_from} {tag_i} (train loss {fi['train_loss']:.4f})", flush=True)
if args.init_from and not args.init_slots:
    f0 = max(cand, key=lambda f: np.mean(list(f["skill"]["val"].values())))
    if src["args"]["H"] != args.H or src["args"]["tracers"] != args.tracers or src["args"]["wscale"] != args.wscale or len(f0["params"]) != len(jobs[0][1]):
        sys.exit("--init-from: H, tracers, wscale or the number of parameters do not match this run")
    jobs[0] = ("learned_W0", np.array(f0["params"], float))
    print(f"start 1 continues {args.init_from} {f0['tag']} (train loss {f0['train_loss']:.4f})", flush=True)
jobs += [("learned", x_noW0)] if not args.skip_no_w0 else []
jobs += [("uniform_W0", np.concatenate([w0, kx]))] if args.sas_family != "uniform" else []
jobs += [("uniform", np.array(kx))] if not args.skip_no_w0 else []
if args.smooth > 0:
    for i, (v, x) in enumerate(jobs):
        if v == "learned_W0":
            print(f"start {i + 1}: initial data loss {data_fun(x, v)[0]:.4f}, penalty {smooth_penalty(x[:mL.n_params], mL)[0]:.3e}, LAM {args.smooth:g}", flush=True)
if os.environ.get("SAS_TEST"):  # gradient check of the full objective, then stop
    for v, x in (jobs[0], jobs[-1], ("uniform_W0", np.concatenate([w0, kx]))):
        x = np.array(x, float) + 0.01
        g = fun(x, v)[1]
        err = []
        for i in range(len(x)):
            hh = 1e-5 * max(1, abs(x[i])); xp = x.copy(); xm = x.copy(); xp[i] += hh; xm[i] -= hh
            err.append(abs((fun(xp, v)[0] - fun(xm, v)[0]) / (2 * hh) - g[i]))
        print("gradient check", v, "n", len(x), "max abs err %.2e, max |g| %.2e" % (max(err), abs(g).max()))
    sys.exit()
t0 = time.time()
with Pool(min(args.procs, len(jobs))) as pool:
    out_jobs = pool.map(job, [(v, x, i + 1) for i, (v, x) in enumerate(jobs)], chunksize=1)
print(f"fits done in {time.time() - t0:.0f}s", flush=True)
out = dict(args=vars(args), label_base=1, flow_model=st.describe(), flow_nse=qnse, reservoir_order=order, b=b.tolist(),
           edges=[e.label() for e in st.edges], c0=c0[:, 0].tolist(), fits=[])
preds = dict(time=data["time"].astype("datetime64[D]").astype(str), Cobs=Cobs, CP=CP, Q=Qsim, Qobs=data["Qobs"])
n_lw = 0
for (variant, _), (x, L, nit, dt, msg) in zip(jobs, out_jobs):
    C, sk, ns, W0, om = evaluate(variant, x)
    tag = variant
    if variant == FAM and n_lw < args.starts:
        n_lw += 1; tag = f"{FAM}_{n_lw}"  # 1-based
    _, _, kap_e, f_in, eps = unpack(x, variant, model(variant))
    eps = (float(eps[0]) if len(FO) == 1 else {TR[k]: float(v) for k, v in zip(FO, eps)}) if FO is not None else None
    pen = smooth_penalty(x[:model(variant).n_params], model(variant))[0]
    k_et = float(kap_e[iET[0], KF]) if KF is not None else None
    f_in = float(f_in) if FI is not None else None
    out["fits"].append(dict(tag=tag, train_loss=L, nit=nit, seconds=dt, stop=msg, skill=sk, n_samples=ns,
                            W0=W0.tolist(), kappa_et=k_et, input_factor=f_in, offset=eps, smooth_penalty=pen, omega=om, params=x.tolist()))
    preds[tag] = C
    print(f"{tag:14s} loss {L:.4f} nit {nit:4d} {dt:5.0f}s W0 {np.round(W0, 0).tolist()} k_et {k_et} f {f_in} eps {eps}",
          json.dumps({nm: {tr: round(v, 3) for tr, v in d.items()} for nm, d in sk.items()}), flush=True)
out["n_samples"] = ns
clim, preds["seasonal_clim"] = baseline_fit(data["time"].astype("datetime64[D]"), Cobs, masks, TR)
out["fits"].append(clim)
print("seasonal_clim ", json.dumps(clim["skill"]), flush=True)
json.dump(out, open(os.path.join(args.outdir, "results.json"), "w"), indent=1)
np.savez(os.path.join(args.outdir, "predictions.npz"), **preds)
print(f"done in {time.time() - t0:.0f}s")
