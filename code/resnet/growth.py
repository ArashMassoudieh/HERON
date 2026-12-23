"""Fitting (L-BFGS with analytic adjoint gradients) and the growth procedure."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .model import ReservoirNet, Structure, Edge, Config, OUT, INT, LOSS, ET, nse, lognse, kge, pbias

SPINUP_REPEATS = 2  # the first year of forcing is prepended this many times (no loss)


def with_spinup(data):
    P, PET = data["P"], data["PET"]
    reps, per = data.get("spinup_repeats", SPINUP_REPEATS), data.get("period", 365)
    k = per * reps
    P2 = np.concatenate([np.tile(P[:per], reps), P])
    PET2 = np.concatenate([np.tile(PET[:per], reps), PET])
    Q2 = np.concatenate([np.zeros(k), data["Qobs"]])
    masks = {name: np.concatenate([np.zeros(k, bool), m]) for name, m in data["masks"].items()}
    return P2, PET2, Q2, masks, k


def base_structure():
    return Structure(1, (Edge(0, ET), Edge(0, OUT)))


def expansions(st: Structure, back_edges: bool = False, two_way_links: bool = False):
    """All one-step growths of a structure: a new reservoir fed by an existing
    one (and draining to the outlet), a fast reservoir taking a share of the rain,
    or a deep-loss flux from a reservoir. With back_edges, also (d): a backward
    edge Rj->Ri for every internal edge Ri->Rj that has none, which makes that
    connection two-way (e.g. capillary rise against percolation). With two_way_links,
    also (e): a two-way link Ri<->Rj (both edges) between two reservoirs that have no
    connection yet, e.g. exchange between a parallel fast store and the soil store."""
    out = []
    for i in range(st.n_res):
        n = st.n_res
        out.append((f"add R{n} fed by R{i}",
                    Structure(n + 1, st.edges + (Edge(i, INT, n), Edge(n, OUT)), tuple(getattr(st, "rain_to", (0,))))))
    n = st.n_res
    rt = tuple(getattr(st, "rain_to", (0,)))
    out.append((f"add fast store R{n} taking a share of rain",
                Structure(n + 1, st.edges + (Edge(n, OUT),), rt + (n,))))
    for i in range(st.n_res):
        if not any(e.src == i and e.kind == LOSS for e in st.edges):
            out.append((f"add deep loss from R{i}", Structure(st.n_res, st.edges + (Edge(i, LOSS),), rt)))
    if back_edges:
        have = {(e.src, e.dst) for e in st.edges if e.kind == INT}
        for e in st.edges:
            if e.kind == INT and (e.dst, e.src) not in have:
                out.append((f"add back edge R{e.dst}->R{e.src}",
                            Structure(st.n_res, st.edges + (Edge(e.dst, INT, e.src),), rt)))
    if two_way_links:
        linked = {frozenset((e.src, e.dst)) for e in st.edges if e.kind == INT}
        for i in range(st.n_res):
            for j in range(i + 1, st.n_res):
                if frozenset((i, j)) not in linked:
                    out.append((f"add two-way link R{i}<->R{j}",
                                Structure(st.n_res, st.edges + (Edge(i, INT, j), Edge(j, INT, i)), rt)))
    return out


def warm_start(parent_st, parent_theta, child_st, cfg, rng):
    """Copy the parent's flux parameters; new fluxes start small."""
    child = ReservoirNet(child_st, cfg)
    parent = ReservoirNet(parent_st, cfg)
    full = child.init_params(rng)
    th = full[:child.n_edge_params].reshape(child.E, child.p_e)
    pmap = {e: j for j, e in enumerate(parent_st.edges)}
    pth = parent_theta[:parent.n_edge_params].reshape(len(parent_st.edges), -1)
    for j, e in enumerate(child_st.edges):
        if e in pmap:
            th[j] = pth[pmap[e]]
        else:
            th[j, :cfg.H] = rng.normal(-3.0, 0.5, cfg.H)  # alpha ~ 0.05
    rain = full[child.n_edge_params:]
    rain[:parent.n_rain] = parent_theta[parent.n_edge_params:]
    rain[parent.n_rain:] = rng.normal(-6.0, 0.3, child.n_rain - parent.n_rain)  # share ~0.25%: child ~ parent
    return np.concatenate([th.ravel(), rain])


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
        _n, _l = nse(Q[mk], Qo[mk]), lognse(Q[mk], Qo[mk], cfg.log_eps)
        out[name] = dict(nse=_n, lognse=_l, hybrid=(1 - cfg.log_weight) * _n + cfg.log_weight * _l, kge=kge(Q[mk], Qo[mk]), pbias=pbias(Q[mk], Qo[mk]),
                         rmse=float(np.sqrt(np.mean((Q[mk] - Qo[mk]) ** 2))),
                         nse_vs_true=nse(Q[mk], np.concatenate([np.zeros(k), data["Q"]])[mk]))
    out["min_storage"] = float(S[k + 1:].min())          # after spin-up
    out["n_negative_storage"] = int((S[k + 1:] < 0).sum())
    return out, Q[k:], S[k + 1:], F[k:]


def _job(args):
    st, cfg, data, theta0, maxiter = args
    th, L, nit = fit(st, cfg, data, theta0, maxiter)
    return th, L, nit
