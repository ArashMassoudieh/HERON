"""Fitting (L-BFGS with analytic adjoint gradients) and the growth procedure."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .model import ReservoirNet, Structure, Edge, Config, OUT, INT, LOSS, ET, nse, kge, pbias

SPINUP_REPEATS = 2  # the first year of forcing is prepended this many times (no loss)


def with_spinup(data):
    P, PET = data["P"], data["PET"]
    k = 365 * SPINUP_REPEATS
    P2 = np.concatenate([np.tile(P[:365], SPINUP_REPEATS), P])
    PET2 = np.concatenate([np.tile(PET[:365], SPINUP_REPEATS), PET])
    Q2 = np.concatenate([np.zeros(k), data["Qobs"]])
    masks = {name: np.concatenate([np.zeros(k, bool), m]) for name, m in data["masks"].items()}
    return P2, PET2, Q2, masks, k


def base_structure():
    return Structure(1, (Edge(0, ET), Edge(0, OUT)))


def expansions(st: Structure):
    """All one-step growths of a structure: a new reservoir fed by an existing
    one (and draining to the outlet), or a deep-loss flux from a reservoir."""
    out = []
    for i in range(st.n_res):
        n = st.n_res
        out.append((f"add R{n} fed by R{i}",
                    Structure(n + 1, st.edges + (Edge(i, INT, n), Edge(n, OUT)))))
    for i in range(st.n_res):
        if not any(e.src == i and e.kind == LOSS for e in st.edges):
            out.append((f"add deep loss from R{i}", Structure(st.n_res, st.edges + (Edge(i, LOSS),))))
    return out


def warm_start(parent_st, parent_theta, child_st, cfg, rng):
    """Copy the parent's flux parameters; new fluxes start small."""
    child = ReservoirNet(child_st, cfg)
    th = child.init_params(rng).reshape(child.E, child.p_e)
    pmap = {e: j for j, e in enumerate(parent_st.edges)}
    pth = parent_theta.reshape(len(parent_st.edges), -1)
    for j, e in enumerate(child_st.edges):
        if e in pmap:
            th[j] = pth[pmap[e]]
        else:
            th[j, :cfg.H] = rng.normal(-3.0, 0.5, cfg.H)  # alpha ~ 0.05
    return th.ravel()


def fit(st, cfg, data, theta0, maxiter=1500):
    P, PET, Q, masks, _ = with_spinup(data)
    m = ReservoirNet(st, cfg)
    bounds = [(-12.0, 8.0)] * m.n_params
    res = minimize(m.loss_grad, theta0, args=(P, PET, Q, masks["train"]), jac=True,
                   method="L-BFGS-B", bounds=bounds,
                   options=dict(maxiter=maxiter, maxfun=2 * maxiter, ftol=1e-11, gtol=1e-8))
    return res.x, float(res.fun), int(res.nit)


def evaluate(st, cfg, data, theta):
    P, PET, Qo, masks, k = with_spinup(data)
    m = ReservoirNet(st, cfg)
    Q, S, F = m.predict(theta, P, PET)
    out = {}
    for name in ["train", "val", "test"]:
        mk = masks[name]
        out[name] = dict(nse=nse(Q[mk], Qo[mk]), kge=kge(Q[mk], Qo[mk]), pbias=pbias(Q[mk], Qo[mk]),
                         nse_vs_true=nse(Q[mk], np.concatenate([np.zeros(k), data["Q"]])[mk]))
    out["min_storage"] = float(S[k + 1:].min())          # after spin-up
    out["n_negative_storage"] = int((S[k + 1:] < 0).sum())
    return out, Q[k:], S[k + 1:], F[k:]


def _job(args):
    st, cfg, data, theta0, maxiter = args
    th, L, nit = fit(st, cfg, data, theta0, maxiter)
    return th, L, nit
