"""Benchmarks and water ages on the synthetic case E1b, where the true ages are known.

Fits, on the E1b training samples (sum over tracers of 1 - NSE), a steady and a flow-weighted gamma LPM (shape, mean,
rain-Cl factor, d18O offset) and the two reservoirs fully mixed (uniform SAS, W0, kappa_ET,Cl). Then compares the share of
the daily discharge younger than 90 and 365 days with the truth: the true SAS laws, W0 and flow, run with daily steps.
usage (repository root): python3 code/synth_benchmarks.py results/sas_e1b OUT.json
"""
import json, os, sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammainc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sas.ages import AgeModel, LEARNED, UNIFORM, tracer_loss, nse
from sas.truth import kappa, structure, TRUE_SAS
from resnet.model import OUT
D, OUTF = sys.argv[1:3]
z = np.load(f"{D}/data.npz", allow_pickle=True); d = {k: z[k] for k in z.files}; M = d["masks"].item()
R = json.load(open(f"{D}/results.json")); st = structure(False); E = len(st.edges); b = np.array([1.0, 0.0])
P, S, F, CP, c0, Co = (d[k] for k in ("P", "S", "F", "CP", "c0", "Cobs")); T = len(P)
iET = [j for j, e in enumerate(st.edges) if e.label() == "ET(R0)"][0]; out_e = [j for j, e in enumerate(st.edges) if e.kind == OUT]
Q = F[:, out_e].sum(1); Tf = int(np.flatnonzero(M["train"]).max()) + 1; TRN = ("d18O", "Cl")
skill = lambda C: {p: {t: float(nse(C[M[p], r], Co[M[p], r])) for r, t in enumerate(TRN)} for p in ("train", "val", "test")}


def sas_young(kinds, par, W0):
    am = AgeModel(st, kinds, kappa(st), K=367); s = am.forward(par, P, b, S, F, CP, c0, store=True, W0=W0)["s"]
    out = []
    for k in (89, 364):  # cumulative bin k holds water younger than k + 1 days
        out.append(sum(F[:, j] * am.omega(par, j, np.clip(s[1:, st.edges[j].src, k] / (S[1:, st.edges[j].src] + W0[st.edges[j].src]), 0, 1)) for j in out_e) / Q)
    return np.array(out)


# ---- two reservoirs, fully mixed
amu = AgeModel(st, [UNIFORM] * E, kappa(st), K=366)
def fu(x):
    W0, kap = x[:2] * 100, kappa(st, x[2]); fw = amu.forward(np.zeros(0), P[:Tf], b, S[:Tf + 1], F[:Tf], CP[:Tf], c0, store=True, W0=W0, kappa=kap)
    L, g = tracer_loss(fw["C"], Co[:Tf], M["train"][:Tf]); _, _, kb, gW = amu.adjoint(np.zeros(0), P[:Tf], b, S[:Tf + 1], F[:Tf], fw, g, W0=W0, full=True)
    return L, np.r_[gW * 100, kb[iET, 1]]
fits, young = [], {}
best = min((minimize(fu, x0, jac=True, method="L-BFGS-B", bounds=[(0, 20)] * 2 + [(0, 1)]) for x0 in ([1, 1, .5], [3, 10, .2], [.3, 3, .8])), key=lambda r: r.fun)
W0u, ku = best.x[:2] * 100, best.x[2]
fits.append(dict(tag="two reservoirs, fully mixed", n_params=3, loss=best.fun, W0=W0u.tolist(), kappa=float(ku), skill=skill(amu.forward(np.zeros(0), P, b, S, F, CP, c0, W0=W0u, kappa=kappa(st, ku))["C"])))
young["two reservoirs, fully mixed"] = sas_young([UNIFORM] * E, np.zeros(0), W0u)

# ---- gamma LPM
clock = dict(steady=np.arange(T + 1.0), flow=np.r_[0, np.cumsum(Q)] / Q.mean())
def weights(q, c, n):
    sh, th = np.exp(q[0]), np.exp(q[1] - q[0]); V = clock[c]
    return -np.diff(gammainc(sh, (V[n + 1] - V[:n + 2]) / th)) * P[:n + 1]
def mix(q, c, days): return np.array([w @ CP[:n + 1] / max(w.sum(), 1e-300) for n in days for w in [weights(q, c, n)]])
trd = np.flatnonzero(M["train"] & np.isfinite(Co).all(1)); sub = trd[::3]  # every third training day for the search
def solve(C, days): return np.sum(C[:, 1] * Co[days, 1]) / np.sum(C[:, 1] ** 2), np.mean(Co[days, 0] - C[:, 0])
def fl(q, c, days):
    C = mix(q, c, days); f, e = solve(C, days); return 2 - nse(C[:, 0] + e, Co[days, 0]) - nse(C[:, 1] * f, Co[days, 1])
for c in clock:
    rr = [minimize(fl, x0, args=(c, sub), method="Nelder-Mead", bounds=[(-3, 3), (1.6, 9.9)], options=dict(xatol=1e-4, fatol=1e-7)) for x0 in ([-.7, 5], [0, 6], [-1, 7])]
    r = min(rr, key=lambda r: r.fun); q = r.x; f, e = solve(mix(q, c, trd), trd); C = mix(q, c, np.arange(T)); C[:, 0] += e; C[:, 1] *= f
    fits.append(dict(tag=f"gamma LPM, {c}", n_params=4, loss=float(fl(q, c, trd)), loss_all_starts=[float(x.fun) for x in rr], shape=float(np.exp(q[0])), mean_days=float(np.exp(q[1])), f=float(f), eps=float(e), skill=skill(C)))
    yy = np.zeros((2, T))
    for n in range(T):
        w = weights(q, c, n); tot = w.sum()
        yy[:, n] = [w[max(0, n + 1 - k):].sum() / tot if tot > 0 else np.nan for k in (90, 365)]
    young[f"gamma LPM, {c}"] = yy

# ---- learned SAS (saved fits) and the truth
for x in R["fits"]:
    if x["tag"].startswith("full"):
        young["learned SAS " + x["tag"]] = sas_young([LEARNED] * E, np.array(x["params"][:-3]), np.array(x["W0"]))
        fits.append(dict(tag="learned SAS " + x["tag"], n_params=len(x["params"]), loss=x["train_loss"], skill=x["skill"], W0=x["W0"]))
kinds = [TRUE_SAS[e.label()][0] for e in st.edges]; am = AgeModel(st, kinds, kappa(st), K=367)
par = np.concatenate([np.log(np.atleast_1d(TRUE_SAS[e.label()][1])) if am.npar_e[j] else [] for j, e in enumerate(st.edges)])
print("true laws", [(e.label(), TRUE_SAS[e.label()]) for e in st.edges], "exp(par)", np.exp(par))
tru = sas_young(kinds, par, np.array(R["W0_true"])); m = M["test"]; w = Q[m] / Q[m].sum()
print("truth: flow-weighted share <90 d %.3f, <365 d %.3f; daily <90 d 5-95%% range %.2f-%.2f" % (*(tru[:, m] @ w), *np.percentile(tru[0, m], [5, 95])))
for x in fits:
    y = young[x["tag"]]; x["ages_test"] = {n: dict(flow_weighted=float(y[i, m] @ w), truth=float(tru[i, m] @ w), rmse=float(np.sqrt(np.mean((y[i, m] - tru[i, m]) ** 2))), corr=float(np.corrcoef(y[i, m], tru[i, m])[0, 1]),
                                      p5_95=np.percentile(y[i, m], [5, 95]).tolist(), truth_p5_95=np.percentile(tru[i, m], [5, 95]).tolist()) for i, n in enumerate(("F90", "F365"))}
    print(f"{x['tag']:30s} p {x['n_params']} loss {x['loss']:.3f} val", [round(v, 3) for v in x["skill"]["val"].values()], "test", [round(v, 3) for v in x["skill"]["test"].values()], {k: x[k] for k in ("shape", "mean_days", "f", "eps", "W0", "kappa") if k in x})
    for n, a in x["ages_test"].items(): print("      ", n, {k: np.round(v, 3).tolist() for k, v in a.items() if "truth" not in k})
json.dump(dict(fits=fits, truth_test=dict(F90=float(tru[0, m] @ w), F365=float(tru[1, m] @ w))), open(OUTF, "w"), indent=1)
np.savez(OUTF.replace(".json", ".npz"), truth=tru, Q=Q, test=m, **{k.replace(" ", "_").replace(",", ""): v for k, v in young.items()})
