"""
Mass-conserving reservoir network with learned, storage-dependent fluxes.

State:   S in R^N (storage of each reservoir, mm)
Fluxes:  F_e = f_e(S_src(e); theta_e)  for every edge e (mm / day)
Balance: S^{n+1} = S^n + dt * ( b P^{n+1} + A F^{n+1} )

    A[i, e] = -1 if e leaves reservoir i, +1 if e enters reservoir i.
    b = unit vector of the reservoir that receives rain (reservoir 0).

Two time-stepping schemes:
    implicit (backward Euler): F^{n+1} = F(S^{n+1}), solved per reservoir with safeguarded Newton.
        Internal edges normally run from lower to higher index (one sweep). Edges that run
        back to a lower index (two-way exchange) are handled by repeating the sweep
        (nonlinear Gauss-Seidel, started from zero storage), which increases monotonically
        to the unique root.
    explicit (forward Euler):  F^{n+1} = F(S^n).

Simulated outlet flow for interval n -> n+1:  Q^{n+1} = c^T F^{n+1}.
This is exactly the mean outflow over the interval in the discrete balance.

Gradients of the loss with respect to all flux parameters are computed
analytically, by a discrete adjoint (one backward sweep) or by forward
sensitivities (verification only).  No automatic differentiation is used.

Flux parameterisation (a monotone one-hidden-layer network):

    x = S / s_ref
    g(x) = sum_k alpha_k [ phi_k(beta_k x + b_k) - phi_k(b_k) ],
           alpha_k = softplus(a_k) > 0,  beta_k = softplus(w_k) > 0,
           phi_k = softplus for the first half of the units, tanh for the rest.

    ordinary flux:  f(S) = q_ref * g(x)                (>= 0, f(0)=0, increasing)
    ET flux:        f(S) = PET * tanh(g(x))           (0 <= ET < PET, increasing)

softplus units give convex shapes, tanh units give concave/saturating shapes,
so the sum can represent convex, concave or S-shaped storage-discharge laws.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import ctypes, os

_LIB = None
try:
    _LIB = ctypes.CDLL(os.path.join(os.path.dirname(__file__), "libcore.so"))
except OSError:
    _LIB = None
_dp = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
_ip = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))

OUT, INT, LOSS, ET = "out", "int", "loss", "et"


# ----------------------------------------------------------------------------
# elementary functions
# ----------------------------------------------------------------------------
def softplus(z):
    return np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z)))


def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def _sp(z):  # scalar softplus
    return z + math.log1p(math.exp(-z)) if z > 0 else math.log1p(math.exp(z))


def _sig(z):
    return 0.5 * (1.0 + math.tanh(0.5 * z))


# ----------------------------------------------------------------------------
# structure
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Edge:
    src: int
    kind: str  # 'out', 'int', 'loss', 'et'
    dst: int = -1  # destination reservoir for kind == 'int'

    def label(self):
        if self.kind == INT:
            return f"R{self.src}->R{self.dst}"
        return {OUT: f"R{self.src}->outlet", LOSS: f"R{self.src}->deep loss",
                ET: f"ET(R{self.src})"}[self.kind]


@dataclass(frozen=True)
class Structure:
    n_res: int
    edges: tuple
    rain_to: tuple = (0,)  # reservoirs that receive rain; shares are learned (softmax)

    def __post_init__(self):
        for e in self.edges:
            if e.kind == INT and not (0 <= e.dst < self.n_res and e.dst != e.src):
                raise ValueError("internal edges must join two different reservoirs")
        if self.rain_to[0] != 0:
            raise ValueError("reservoir 0 must receive rain")

    @property
    def cyclic(self):
        """True if some internal edge runs back to a lower index (two-way exchange)."""
        return any(e.kind == INT and e.dst < e.src for e in self.edges)

    def describe(self):
        r = "" if len(self.rain_to) == 1 else "; rain split to " + "/".join(f"R{i}" for i in self.rain_to)
        return f"{self.n_res} reservoir(s): " + ", ".join(e.label() for e in self.edges) + r

    def key(self):
        return (self.n_res, tuple(sorted((e.src, e.kind, e.dst) for e in self.edges)), tuple(self.rain_to))


@dataclass
class Config:
    H: int = 4            # hidden units per flux network (half softplus, half tanh)
    s_ref: float = 100.0  # storage scale (mm)
    q_ref: float = 1.0    # flux scale (mm/day)
    dt: float = 1.0       # forcing / observation interval (day)
    substeps: int = 1     # model steps per interval (h = dt / substeps); Q is averaged per interval
    scheme: str = "implicit"
    vol_weight: float = 0.1   # weight of squared relative volume error in loss
    l2: float = 1e-6          # ridge penalty on raw parameters
    newton_tol: float = 1e-12
    sweep_tol: float = 1e-13  # Gauss-Seidel sweeps (two-way exchange only)
    max_sweeps: int = 1000
    use_c: bool = True        # use the compiled loops in core.c when available
    objective: str = "nse"    # "nse": squared errors of Q; "lognse": squared errors of log(Q + eps)
    log_eps: float = 0.01     # eps = log_eps * mean observed Q over the fitted period
    log_weight: float = 0.5   # "hybrid": weight w on the log-Q term, (1 - w) on the Q term


# ----------------------------------------------------------------------------
# flux evaluation (vectorised over any array of storages)
# ----------------------------------------------------------------------------
def _unit_types(H):
    is_sp = np.zeros(H, bool)
    is_sp[: (H + 1) // 2] = True
    return is_sp


def flux_g(theta_e, x, H):
    """g(x), dg/dx, dg/dtheta for one flux network. x: array (T,).
    Returns g (T,), gx (T,), gth (T, 3H) ordered [a(H), w(H), b(H)]."""
    a, w, b = theta_e[:H], theta_e[H:2 * H], theta_e[2 * H:]
    alpha, beta = softplus(a), softplus(w)
    is_sp = _unit_types(H)
    z = beta[None, :] * x[:, None] + b[None, :]
    phi = np.where(is_sp, softplus(z), np.tanh(z))
    dphi = np.where(is_sp, sigmoid(z), 1.0 - np.tanh(z) ** 2)
    phi0 = np.where(is_sp, softplus(b), np.tanh(b))
    dphi0 = np.where(is_sp, sigmoid(b), 1.0 - np.tanh(b) ** 2)
    diff = phi - phi0[None, :]
    g = diff @ alpha
    gx = (dphi * (alpha * beta)[None, :]).sum(1)
    ga = diff * sigmoid(a)[None, :]
    gw = alpha[None, :] * dphi * x[:, None] * sigmoid(w)[None, :]
    gb = alpha[None, :] * (dphi - dphi0[None, :])
    return g, gx, np.concatenate([ga, gw, gb], axis=1)


def edge_flux(theta_e, kind, S, pet, cfg):
    """Flux value, dF/dS, dF/dtheta for an edge at storages S (T,)."""
    x = S / cfg.s_ref
    g, gx, gth = flux_g(theta_e, x, cfg.H)
    if kind == ET:
        t = np.tanh(g)
        s = pet * (1.0 - t * t)
        return pet * t, s * gx / cfg.s_ref, s[:, None] * gth
    return cfg.q_ref * g, cfg.q_ref * gx / cfg.s_ref, cfg.q_ref * gth


class _ScalarFlux:
    """Fast scalar evaluation of f and df/dS for the Newton solve."""

    def __init__(self, theta_e, kind, cfg):
        H = cfg.H
        a, w, b = theta_e[:H], theta_e[H:2 * H], theta_e[2 * H:]
        self.units = []
        is_sp = _unit_types(H)
        for k in range(H):
            al, be = _sp(a[k]), _sp(w[k])
            sp = bool(is_sp[k])
            p0 = _sp(b[k]) if sp else math.tanh(b[k])
            self.units.append((al, be, float(b[k]), sp, p0))
        self.et = kind == ET
        self.qref, self.sref = cfg.q_ref, cfg.s_ref

    def __call__(self, S, pet):
        x = S / self.sref
        g = gx = 0.0
        for al, be, bk, sp, p0 in self.units:
            z = be * x + bk
            if sp:
                g += al * (_sp(z) - p0)
                gx += al * be * _sig(z)
            else:
                t = math.tanh(z)
                g += al * (t - p0)
                gx += al * be * (1.0 - t * t)
        if self.et:
            t = math.tanh(g)
            return pet * t, pet * (1.0 - t * t) * gx / self.sref
        return self.qref * g, self.qref * gx / self.sref


# ----------------------------------------------------------------------------
# the model
# ----------------------------------------------------------------------------
class ReservoirNet:
    def __init__(self, structure: Structure, cfg: Config = Config()):
        self.st, self.cfg = structure, cfg
        self.E, self.N = len(structure.edges), structure.n_res
        self.p_e = 3 * cfg.H
        self.rain_to = tuple(getattr(structure, "rain_to", (0,)))
        self.n_rain = len(self.rain_to) - 1
        self.n_edge_params = self.E * self.p_e
        self.n_params = self.n_edge_params + self.n_rain
        self.A = np.zeros((self.N, self.E))
        self.c = np.zeros(self.E)
        for j, e in enumerate(structure.edges):
            self.A[e.src, j] = -1.0
            if e.kind == INT:
                self.A[e.dst, j] = 1.0
            if e.kind == OUT:
                self.c[j] = 1.0
        self.out_edges = [[j for j, e in enumerate(structure.edges) if e.src == i] for i in range(self.N)]
        self.in_edges = [[j for j, e in enumerate(structure.edges) if e.kind == INT and e.dst == i]
                         for i in range(self.N)]

    # -- parameters ---------------------------------------------------------
    def split(self, theta):
        return theta[:self.n_edge_params].reshape(self.E, self.p_e)

    def rain_b(self, theta):
        """Rain-routing vector b (N,) and db/d(logits) (N, n_rain). Shares are a
        softmax over [0, logits] for the reservoirs in rain_to."""
        z = np.concatenate([[0.0], theta[self.n_edge_params:]])
        w = np.exp(z - z.max()); w /= w.sum()
        b = np.zeros(self.N); db = np.zeros((self.N, self.n_rain))
        for k, i in enumerate(self.rain_to):
            b[i] = w[k]
            for q in range(self.n_rain):
                db[i, q] = w[k] * ((k == q + 1) - w[q + 1])
        return b, db

    def init_params(self, rng, scale=1.0):
        H = self.cfg.H
        th = np.zeros((self.E, self.p_e))
        for j in range(self.E):
            th[j, :H] = rng.normal(-1.5, 0.5 * scale, H)
            th[j, H:2 * H] = rng.normal(0.0, 0.7 * scale, H)
            th[j, 2 * H:] = rng.normal(0.0, 1.0 * scale, H)
        return np.concatenate([th.ravel(), rng.normal(-1.5, 0.3, self.n_rain)])

    # -- forward ------------------------------------------------------------
    def expand(self, P, PET):
        m = self.cfg.substeps
        return np.repeat(P, m), np.repeat(PET, m), self.cfg.dt / m

    def simulate(self, theta, P, PET, S0=None):
        """Simulate on the model time step (forcing held constant within an
        interval). Returns storages S (T*m+1, N) and the state at which each
        step's fluxes are evaluated, sigma (T*m, N)."""
        Ps, PETs, h = self.expand(P, PET)
        return self._simulate(theta, Ps, PETs, h, S0)

    def _simulate(self, theta, P, PET, dt, S0=None):
        if self.cfg.use_c and _LIB is not None:
            return self._simulate_c(theta, P, PET, dt, S0)
        return self._simulate_py(theta, P, PET, dt, S0)

    def _arrays(self):
        src = np.array([e.src for e in self.st.edges], dtype=np.int32)
        dst = np.array([e.dst if e.kind == INT else -1 for e in self.st.edges], dtype=np.int32)
        iset = np.array([e.kind == ET for e in self.st.edges], dtype=np.int32)
        return src, dst, iset

    def _simulate_c(self, theta, P, PET, dt, S0=None):
        cfg, N, T, H = self.cfg, self.N, len(P), self.cfg.H
        th = self.split(theta)
        a, w, b = th[:, :H], th[:, H:2 * H], th[:, 2 * H:]
        issp = _unit_types(H)
        al = np.ascontiguousarray(softplus(a)); be = np.ascontiguousarray(softplus(w))
        bb = np.ascontiguousarray(b)
        p0 = np.ascontiguousarray(np.where(issp[None, :], softplus(b), np.tanh(b)))
        src, dst, iset = self._arrays()
        S = np.zeros((T + 1, N))
        if S0 is not None:
            S[0] = S0
        P = np.ascontiguousarray(P, dtype=float); PET = np.ascontiguousarray(PET, dtype=float)
        sch = 1 if cfg.scheme == "implicit" else 0
        bvec = np.ascontiguousarray(self.rain_b(theta)[0])
        _LIB.simulate(T, N, self.E, H, _dp(bvec), _dp(P), _dp(PET), ctypes.c_double(dt), ctypes.c_double(cfg.s_ref),
                      ctypes.c_double(cfg.q_ref), _ip(src), _ip(dst), _ip(iset), _dp(al), _dp(be), _dp(bb),
                      _dp(p0), _ip(issp.astype(np.int32)), sch, ctypes.c_double(cfg.newton_tol),
                      int(self.st.cyclic), cfg.max_sweeps, ctypes.c_double(cfg.sweep_tol), _dp(S))
        return S, (S[1:] if sch == 1 else S[:-1])

    def _simulate_py(self, theta, P, PET, dt, S0=None):
        cfg, N, T = self.cfg, self.N, len(P)
        th = self.split(theta)
        bvec = self.rain_b(theta)[0]
        fl = [_ScalarFlux(th[j], e.kind, cfg) for j, e in enumerate(self.st.edges)]
        S = np.zeros((T + 1, N))
        if S0 is not None:
            S[0] = S0
        if cfg.scheme == "implicit":
            cyc = self.st.cyclic
            for n in range(T):
                p, pet = P[n], PET[n]
                Fcur = [0.0] * self.E   # sweep 0 starts from zero storage: back-edge fluxes are 0
                prev = np.zeros(N)
                for sweep in range(cfg.max_sweeps if cyc else 1):
                    for i in range(N):
                        inflow = bvec[i] * p
                        for j in self.in_edges[i]:
                            inflow += Fcur[j]
                        r = S[n, i] + dt * inflow
                        outs = self.out_edges[i]
                        s = self._newton(fl, outs, r, S[n, i], pet, dt)
                        S[n + 1, i] = s
                        for j in outs:
                            Fcur[j] = fl[j](s, pet)[0]
                    if cyc:
                        if np.all(np.abs(S[n + 1] - prev) <= cfg.sweep_tol * np.maximum(1.0, S[n + 1])):
                            break
                        prev = S[n + 1].copy()
            sigma = S[1:]
        else:
            for n in range(T):
                p, pet = P[n], PET[n]
                F = [fl[j](S[n, e.src], pet)[0] for j, e in enumerate(self.st.edges)]
                S[n + 1] = S[n] + dt * (self.A @ np.array(F))
                S[n + 1] += dt * p * bvec
            sigma = S[:-1]
        return S, sigma

    def _newton(self, fl, outs, r, s_init, pet, dt):
        """Solve s + dt * sum_out f(s) = r on [0, r] (monotone residual)."""
        if r <= 0.0:
            return 0.0
        lo, hi = 0.0, r
        s = min(max(s_init, lo), hi)
        tol = self.cfg.newton_tol * max(1.0, r)
        for _ in range(100):
            G, dG = s - r, 1.0
            for j in outs:
                f, df = fl[j](s, pet)
                G += dt * f
                dG += dt * df
            if abs(G) < tol:
                return s
            if G > 0:
                hi = s
            else:
                lo = s
            s_new = s - G / dG
            if not (lo < s_new < hi):
                s_new = 0.5 * (lo + hi)
            if abs(s_new - s) < 1e-15 * max(1.0, s):
                return s_new
            s = s_new
        return s

    def fluxes(self, theta, sigma, PET):
        """All fluxes and their derivatives along a trajectory (vectorised)."""
        th = self.split(theta)
        T = sigma.shape[0]
        F = np.zeros((T, self.E))
        dFdS = np.zeros((T, self.E))
        dFdth = np.zeros((T, self.E, self.p_e))
        for j, e in enumerate(self.st.edges):
            F[:, j], dFdS[:, j], dFdth[:, j] = edge_flux(th[j], e.kind, sigma[:, e.src], PET, self.cfg)
        return F, dFdS, dFdth

    def predict(self, theta, P, PET, S0=None):
        """Interval-mean outlet flow Q (T,), storages at interval ends S (T+1, N),
        interval-mean fluxes F (T, E)."""
        m = self.cfg.substeps
        Ps, PETs, h = self.expand(P, PET)
        S, sigma = self._simulate(theta, Ps, PETs, h, S0)
        F, _, _ = self.fluxes(theta, sigma, PETs)
        Fm = F.reshape(-1, m, self.E).mean(1)
        return Fm @ self.c, S[::m], Fm

    # -- loss ---------------------------------------------------------------
    def _loss_terms(self, Q, Qobs, mask):
        """L = (1-w) SSE(Q)/SS(Q) + w SSE(log(Q+eps))/SS(log(Q+eps))
               + vw * (sum_m Q - sum_m Qo)^2 / (sum_m Qo)^2,
        with w = 0 ("nse"), 1 ("lognse") or cfg.log_weight ("hybrid"). Returns L and dL/dQ (T,)."""
        m = mask
        qo = Qobs[m]
        q = Q[m]
        w = {"nse": 0.0, "lognse": 1.0, "hybrid": self.cfg.log_weight}[self.cfg.objective]
        L = 0.0
        dq = np.zeros_like(q)
        if w < 1.0:
            ss = ((qo - qo.mean()) ** 2).sum()
            r = q - qo
            L += (1.0 - w) * (r ** 2).sum() / ss
            dq += (1.0 - w) * 2 * r / ss
        if w > 0.0:
            eps = self.cfg.log_eps * qo.mean()
            qp = np.maximum(q, 0.0) + eps
            zo = np.log(qo + eps); r = np.log(qp) - zo
            ss = ((zo - zo.mean()) ** 2).sum()
            L += w * (r ** 2).sum() / ss
            dq += w * 2 * r / (ss * qp)
        vol = qo.sum()
        dv = q.sum() - vol
        L += self.cfg.vol_weight * dv ** 2 / vol ** 2
        dQ = np.zeros_like(Q)
        dQ[m] = dq + 2 * self.cfg.vol_weight * dv / vol ** 2
        return L, dQ

    def loss(self, theta, P, PET, Qobs, mask, S0=None):
        Q, _, _ = self.predict(theta, P, PET, S0)
        L, _ = self._loss_terms(Q, Qobs, mask)
        return L + self.cfg.l2 * theta @ theta

    # -- gradient: discrete adjoint -------------------------------------------
    def loss_grad(self, theta, P, PET, Qobs, mask, S0=None):
        cfg, N, E, m = self.cfg, self.N, self.E, self.cfg.substeps
        P, PET, dt = self.expand(P, PET)
        T = len(P)
        S, sigma = self._simulate(theta, P, PET, dt, S0)
        F, dFdS, dFdth = self.fluxes(theta, sigma, PET)
        Q = (F @ self.c).reshape(-1, m).mean(1)
        L, dQ = self._loss_terms(Q, Qobs, mask)
        dQ = np.repeat(dQ, m) / m   # d L / d Q_substep
        # partial dl_n/dF_e = dQ_n * c_e ; dl_n/dsigma_i = sum_{e from i} dQ_n c_e dFdS_e
        src = np.array([e.src for e in self.st.edges])
        dst = np.array([e.dst if e.kind == INT else -1 for e in self.st.edges])
        lF = dQ[:, None] * self.c[None, :]                     # (T, E)
        lS = np.zeros((T, N))
        for j in range(E):
            lS[:, src[j]] += lF[:, j] * dFdS[:, j]
        lam = np.zeros((T, N))  # lam[n] multiplies residual of interval n (state S^{n+1})
        nxt = np.zeros(N)
        if cfg.use_c and _LIB is not None:
            dC = np.ascontiguousarray(dFdS); lSC = np.ascontiguousarray(lS)
            s32, d32, _ = self._arrays()
            _LIB.adjoint(T, N, E, _ip(s32), _ip(d32), ctypes.c_double(dt), 1 if cfg.scheme == "implicit" else 0,
                         int(self.st.cyclic), _dp(dC), _dp(lSC), _dp(lam))
        elif cfg.scheme == "implicit" and self.st.cyclic:
            # J^T lam_n = lS_n + lam_{n+1},  J = I - dt A D(S^{n+1}), a general (M-matrix) solve
            for n in range(T - 1, -1, -1):
                J = np.eye(N)
                for j in range(E):
                    J[src[j], src[j]] += dt * dFdS[n, j]
                    if dst[j] >= 0:
                        J[dst[j], src[j]] -= dt * dFdS[n, j]
                lam[n] = np.linalg.solve(J.T, lS[n] + nxt)
                nxt = lam[n]
        elif cfg.scheme == "implicit":
            # J^T lam_n = lS_n + lam_{n+1},  J = I - dt A D(S^{n+1})  (upper-triangular J^T)
            for n in range(T - 1, -1, -1):
                rhs = lS[n] + nxt
                d = dFdS[n]
                lam_n = np.zeros(N)
                for i in range(N - 1, -1, -1):
                    diag = 1.0
                    acc = rhs[i]
                    for j in self.out_edges[i]:
                        diag += dt * d[j]
                        if dst[j] >= 0:  # J[dst, i] = -dt d_j
                            acc += dt * d[j] * lam_n[dst[j]]
                    lam_n[i] = acc / diag
                lam[n] = lam_n
                nxt = lam_n
        else:
            # mu_n = dL/dS^n (total); S^{n+1} = S^n + dt(bP + A F(S^n))
            # lam[n] := mu_{n+1}  (adjoint of the state produced by interval n)
            mu_next = np.zeros(N)  # mu_T = 0
            for n in range(T - 1, -1, -1):
                lam[n] = mu_next
                d = dFdS[n]
                mu = lS[n] + mu_next
                for j in range(E):
                    gj = mu_next[dst[j]] if dst[j] >= 0 else 0.0
                    mu[src[j]] += dt * d[j] * (gj - mu_next[src[j]])
                mu_next = mu
        # dL/dtheta_e = sum_n [ lF_ne + dt (lam_dst - lam_src) ] dF_ne/dtheta_e
        lam_dst = np.where(dst[None, :] >= 0, lam[:, np.maximum(dst, 0)], 0.0)
        wgt = lF + dt * (lam_dst - lam[:, src])               # (T, E)
        grad = np.einsum("te,tep->ep", wgt, dFdth).ravel()
        if self.n_rain:
            # R = S^{n+1} - S^n - dt (b P + A F)  ->  dL/dz = sum_n dt P_n lam_n^T db/dz
            _, db = self.rain_b(theta)
            grad = np.concatenate([grad, dt * (P @ lam) @ db])
        return L + cfg.l2 * theta @ theta, grad + 2 * cfg.l2 * theta

    # -- gradient: forward sensitivities (verification) ---------------------
    def loss_grad_forward(self, theta, P, PET, Qobs, mask, S0=None):
        cfg, N, E, m = self.cfg, self.N, self.E, self.cfg.substeps
        P, PET, dt = self.expand(P, PET)
        T = len(P)
        S, sigma = self._simulate(theta, P, PET, dt, S0)
        F, dFdS, dFdth = self.fluxes(theta, sigma, PET)
        Q = (F @ self.c).reshape(-1, m).mean(1)
        L, dQ = self._loss_terms(Q, Qobs, mask)
        dQ = np.repeat(dQ, m) / m   # d L / d Q_substep
        npar = self.n_params
        src = [e.src for e in self.st.edges]
        Z = np.zeros((N, npar))  # dS^n / dtheta
        grad = np.zeros(npar)
        Brain = np.zeros((N, npar))
        Brain[:, self.n_edge_params:] = self.rain_b(theta)[1]
        for n in range(T):
            D = np.zeros((E, N))
            D[np.arange(E), src] = dFdS[n]
            Fth = np.zeros((E, npar))
            for j in range(E):
                Fth[j, j * self.p_e:(j + 1) * self.p_e] = dFdth[n, j]
            if cfg.scheme == "implicit":
                J = np.eye(N) - dt * self.A @ D
                Z = np.linalg.solve(J, Z + dt * self.A @ Fth + dt * P[n] * Brain)   # Z^{n+1}
                dF = D @ Z + Fth
            else:
                dF = D @ Z + Fth                                 # at S^n
                Z = Z + dt * self.A @ dF + dt * P[n] * Brain
            grad += dQ[n] * (self.c @ dF)
        return L + cfg.l2 * theta @ theta, grad + 2 * cfg.l2 * theta


# ----------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------
def nse(q, qo):
    return 1.0 - ((q - qo) ** 2).sum() / ((qo - qo.mean()) ** 2).sum()


def lognse(q, qo, frac=0.01):
    eps = frac * qo.mean()
    return nse(np.log(np.maximum(q, 0) + eps), np.log(qo + eps))


def kge(q, qo):
    r = np.corrcoef(q, qo)[0, 1]
    return 1.0 - math.sqrt((r - 1) ** 2 + (q.std() / qo.std() - 1) ** 2 + (q.mean() / qo.mean() - 1) ** 2)


def pbias(q, qo):
    return 100.0 * (q.sum() - qo.sum()) / qo.sum()
