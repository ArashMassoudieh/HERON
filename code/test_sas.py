"""Checks for the age/tracer layer (code/sas): mass balance of water ages and of
both tracers, and the adjoint gradient against central finite differences (step 1e-4), for
learned, power-law and 1-(1-u)^k SAS functions, with and without a deep loss.

The chloride loss has a round-off floor of about 1e-9 (relative) from bins that ET has
nearly emptied, so finite-difference steps much below 1e-4 measure that noise, not the gradient.

usage: python3 test_sas.py [OUT.json]
"""
import json, sys, time
import numpy as np
from resnet.model import Edge, OUT
from sas.ages import AgeModel, LEARNED, POWER, YOUNG, tracer_loss
from sas.truth import structure, kappa, flow_truth, tracer_input
from resnet.synthetic import forcing

rows = []
P, PET = forcing(3, 0)
T = len(P)
CP = tracer_input(T)
for deep in (0.0, 0.004):
    st = structure(deep > 0)
    S, F = flow_truth(P, PET, m=1, deep_loss=deep)
    c0 = np.array([[-8.0, -8.0], [2.5, 2.5]])
    b = np.array([1.0, 0.0])
    for kind in (LEARNED, POWER, YOUNG):
        am = AgeModel(st, [kind] * len(st.edges), kappa(st), K=200, h=1.0)
        rng = np.random.default_rng(1)
        par = am.init_params(rng)
        fw = am.forward(par, P, b, S, F, CP, c0, store=True, flux_conc=True)
        # mass balance over the run: storage(T) - storage(0) = in - out
        s, c = fw["s"], fw["c"]
        ds = np.diff(np.concatenate([np.zeros((T + 1, 2, 1)), s], 2), axis=2)
        mass = (c * ds[:, None]).sum((2, 3))            # (T+1, R)
        Cf = fw["Cflux"]
        kap = kappa(st)
        out = (F[:, :, None] * Cf * kap[None]).sum(1)  # solute leaving each reservoir by all fluxes ...
        # ... minus what internal edges deliver to the next reservoir
        internal = [j for j, e in enumerate(st.edges) if e.dst >= 0 and e.kind == "int"]
        out -= (F[:, internal, None] * Cf[:, internal] * kap[None, internal]).sum(1)
        inp = P[:, None] * CP
        err_m = np.abs(mass[-1] - mass[0] - (inp - out).sum(0)) / np.abs(inp).sum(0)
        err_w = np.abs(s[1:, :, -1] - S[1:]).max()
        mask = np.arange(T) >= 200
        Cobs = fw["C"] + np.random.default_rng(2).normal(0, 0.2, fw["C"].shape)
        def L(p):
            return tracer_loss(am.forward(p, P, b, S, F, CP, c0)["C"], Cobs, mask)[0]
        t0 = time.time()
        fw = am.forward(par, P, b, S, F, CP, c0, store=True)
        Lv, gC = tracer_loss(fw["C"], Cobs, mask)
        g = am.adjoint(par, P, b, S, F, fw, gC)
        ta = time.time() - t0
        idx = rng.choice(am.n_params, min(10, am.n_params), replace=False)
        fd = []
        for k in idx:
            hh = 1e-4
            pp, pm = par.copy(), par.copy(); pp[k] += hh; pm[k] -= hh
            fd.append((L(pp) - L(pm)) / (2 * hh))
        fd = np.array(fd)
        rel = np.abs(g[idx] - fd) / np.abs(fd).max()
        row = dict(deep_loss=deep, kind={LEARNED: "learned", POWER: "power", YOUNG: "young"}[kind], params=am.n_params,
                   water_last_bin_err=float(err_w), solute_balance_rel_err=err_m.tolist(),
                   grad_err_over_max_grad=float(rel.max()), forward_plus_adjoint_s=ta)
        print(row, flush=True)
        for k, a_, f_ in zip(idx, g[idx], fd):
            print(f"    par[{k:2d}] adjoint={a_: .6e} FD={f_: .6e}")
        rows.append(row)
if len(sys.argv) > 1:
    json.dump(rows, open(sys.argv[1], "w"), indent=1)
