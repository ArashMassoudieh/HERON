"""Water ages and tracers on a HERON reservoir network (one-way coupled to the flow).

Every reservoir carries age-ranked storage; every edge draws its water ages
through its own storage selection (SAS) function Om_e(u), u = S_T / S in [0, 1].
Tracers are carried by the water (kappa = 1) or left behind (kappa = 0, chloride
under evapotranspiration). The forward step and its adjoint are in core_sas.c;
this module only packs arguments. See HERON_SAS formulation note, Sections 2-6.
"""
from __future__ import annotations

import ctypes
import os
import subprocess

import numpy as np

from resnet.model import INT, OUT, ET, softplus

_HERE = os.path.dirname(os.path.abspath(__file__))
_SO = os.path.join(_HERE, "libsas.so")
if not os.path.exists(_SO) or os.path.getmtime(_SO) < os.path.getmtime(os.path.join(_HERE, "core_sas.c")):
    subprocess.check_call(["gcc", "-O3", "-shared", "-fPIC", "-o", _SO, os.path.join(_HERE, "core_sas.c"), "-lm"])
_LIB = ctypes.CDLL(_SO)
_dp = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
_ip = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))

LEARNED, POWER, UNIFORM, YOUNG, GAMMA = 0, 1, 2, 3, 4
_NPAR = {LEARNED: None, POWER: 1, UNIFORM: 0, YOUNG: 1, GAMMA: 2}


def omega_learned(phi, u, H):
    """Om(u) = g(u) / g(1) with HERON's monotone network g (numpy, for plots/checks)."""
    from resnet.model import flux_g
    g, _, _ = flux_g(phi, np.asarray(u, float), H)
    g1, _, _ = flux_g(phi, np.array([1.0]), H)
    return g / g1[0]


class AgeModel:
    """structure: a resnet.model.Structure (acyclic). kinds: SAS family per edge.
    kappa: (E, R) array, tracer r moves with edge e's water (1) or stays (0)."""

    def __init__(self, structure, kinds, kappa, K, h=1.0, H=4):
        self.st, self.K, self.h, self.H = structure, int(K), float(h), int(H)
        self.E, self.N = len(structure.edges), structure.n_res
        if any(e.kind == INT and e.dst < e.src for e in structure.edges):
            raise ValueError("ages: internal edges must run from lower to higher index")
        self.kinds = np.ascontiguousarray(kinds, dtype=np.int32)
        self.kappa = np.ascontiguousarray(np.asarray(kappa, float).reshape(self.E, -1))
        self.R = self.kappa.shape[1]
        npar = [3 * H if k == LEARNED else _NPAR[k] for k in self.kinds]
        self.poff = np.ascontiguousarray(np.concatenate([[0], np.cumsum(npar)[:-1]]), dtype=np.int32)
        self.npar_e = npar
        self.n_params = int(sum(npar))
        self.src = np.array([e.src for e in structure.edges], np.int32)
        self.dst = np.array([e.dst if e.kind == INT else -1 for e in structure.edges], np.int32)
        self.isout = np.array([e.kind == OUT for e in structure.edges], np.int32)

    def edge_params(self, par, e):
        o = self.poff[e]
        return par[o:o + self.npar_e[e]]

    def omega(self, par, e, u):
        k = self.kinds[e]
        p = self.edge_params(par, e)
        if k == LEARNED:
            return omega_learned(p, u, self.H)
        if k == POWER:
            return np.asarray(u, float) ** np.exp(p[0])
        if k == YOUNG:
            return 1.0 - (1.0 - np.asarray(u, float)) ** np.exp(p[0])
        if k == GAMMA:
            from scipy.special import gammainc
            a, th = np.exp(p)
            return gammainc(a, np.asarray(u, float) / th) / gammainc(a, 1.0 / th)
        return np.asarray(u, float)

    def init_params(self, rng, scale=1.0):
        out = []
        for k in self.kinds:
            if k == LEARNED:
                H = self.H
                out += [rng.normal(-0.5, 0.5 * scale, H), rng.normal(0.5, 0.7 * scale, H), rng.normal(0.0, 1.0 * scale, H)]
            elif k in (POWER, YOUNG):
                out.append(rng.normal(0.0, 0.3 * scale, 1))
            elif k == GAMMA:  # log shape, log scale
                out += [rng.normal(0.0, 0.3 * scale, 1), rng.normal(0.0, 0.5 * scale, 1)]
        return np.concatenate(out) if out else np.zeros(0)

    def _args(self, par):
        par = np.ascontiguousarray(par, float)
        return (self.src, self.dst, self.isout, self.kappa, self.kinds, self.H, par, self.poff)

    def forward(self, par, P, b, S, F, CP, c0, store=False, flux_conc=False, W0=None, kappa=None):
        """P (T,), b (N,), S (T+1, N), F (T, E), CP (T, R), c0 (R, N).
        W0 (N,): passive storage per reservoir, a mixing volume that no flux law sees (Benettin et al.
        2015); the ages run on S + W0. kappa (E, R): overrides the model's partition factors.
        Returns outlet concentration Cout (T, R); with store=True also the states."""
        T, N, E, K, R = len(P), self.N, self.E, self.K, self.R
        if W0 is not None:
            S = np.asarray(S, float) + np.asarray(W0, float)[None, :]
        if kappa is not None:
            self.kappa = np.ascontiguousarray(np.asarray(kappa, float).reshape(E, R))
        slots = T + 1 if store else 2
        s_all = np.zeros(slots * N * K)
        dm_all = np.zeros(slots * R * N * K)
        c_all = np.zeros(slots * R * N * K)
        Cout = np.zeros(T * R)
        Cflux = np.zeros(T * E * R) if flux_conc else None
        A = [np.ascontiguousarray(x, float) for x in (P, b, S, F, CP, c0)]
        src, dst, isout, kap, kinds, H, par, poff = self._args(par)
        rc = _LIB.sas_forward(T, N, E, K, R, ctypes.c_double(self.h), _ip(src), _ip(dst), _ip(isout), _dp(kap),
                              _ip(kinds), H, _dp(par), _ip(poff), *[_dp(x) for x in A], int(store),
                              _dp(s_all), _dp(dm_all), _dp(c_all), _dp(Cout),
                              _dp(Cflux) if flux_conc else None)
        if rc != 0:
            raise RuntimeError("sas_forward failed")
        out = dict(C=Cout.reshape(T, R))
        if flux_conc:
            out["Cflux"] = Cflux.reshape(T, E, R)
        if store:
            out.update(s=s_all.reshape(slots, N, K), c=c_all.reshape(slots, R, N, K), _s=s_all, _c=c_all)
        return out

    def adjoint(self, par, P, b, S, F, fw, gC, W0=None, full=False):
        """dL/dpar for dL/dCout = gC (T, R), from a forward run with store=True (same W0 and kappa).
        full=True returns (dL/dpar, dL/dS (T+1, N), dL/dkappa (E, R), dL/dW0 (N,))."""
        T, N, E, K, R = len(P), self.N, self.E, self.K, self.R
        if W0 is not None:
            S = np.asarray(S, float) + np.asarray(W0, float)[None, :]
        grad = np.zeros(max(self.n_params, 1))
        Sbar = np.zeros((T + 1) * N)
        kbar = np.zeros(E * R)
        A = [np.ascontiguousarray(x, float) for x in (P, b, S, F)]
        src, dst, isout, kap, kinds, H, par, poff = self._args(par)
        gC = np.ascontiguousarray(gC, float)
        rc = _LIB.sas_adjoint(T, N, E, K, R, ctypes.c_double(self.h), _ip(src), _ip(dst), _ip(isout), _dp(kap),
                              _ip(kinds), H, _dp(par), _ip(poff), *[_dp(x) for x in A],
                              _dp(fw["_s"]), _dp(fw["_c"]), _dp(gC), _dp(grad), _dp(Sbar), _dp(kbar))
        if rc != 0:
            raise RuntimeError("sas_adjoint failed")
        if not full:
            return grad[:self.n_params]
        Sbar = Sbar.reshape(T + 1, N)
        return grad[:self.n_params], Sbar, kbar.reshape(E, R), Sbar.sum(0)


def tracer_loss(C, Cobs, mask, weights=None):
    """Sum over tracers of SSE / SS (one minus NSE) on the masked, observed steps.
    Cobs may hold NaN where there is no sample. Returns L and dL/dC."""
    T, R = Cobs.shape
    w = np.ones(R) if weights is None else np.asarray(weights, float)
    L, g = 0.0, np.zeros_like(C)
    for r in range(R):
        m = mask & np.isfinite(Cobs[:, r])
        co = Cobs[m, r]
        ss = ((co - co.mean()) ** 2).sum()
        res = C[m, r] - co
        L += w[r] * (res ** 2).sum() / ss
        g[m, r] = w[r] * 2 * res / ss
    return L, g


def nse(c, co):
    m = np.isfinite(co)
    return 1.0 - ((c[m] - co[m]) ** 2).sum() / ((co[m] - co[m].mean()) ** 2).sum()
