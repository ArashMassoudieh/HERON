"""Synthetic 'true' watershed with known SAS functions and two tracers.

Flow: the two-reservoir truth of resnet/synthetic.py (soil R0 with ET, quickflow
and percolation; groundwater R1 with baseflow), optionally with a deep loss from
R1, integrated by backward Euler with `m` substeps per day.

Ages: known SAS functions
    ET(R0)      1 - (1-u)^2     (prefers young water)
    R0->outlet  1 - (1-u)^3.5   (strongly prefers young water)
    R0->R1      u               (uniform)
    R1->outlet  u^1.5           (prefers old water)
    R1 deep loss u              (uniform)
Young preference uses 1 - (1-u)^k, whose density at u = 0 is finite. A power
law u^k with k < 1 has infinite density there; for a flux that leaves solute
behind (chloride under ET) the youngest water is then evaporated completely and
the stranded solute makes the chloride solution depend on the age-bin width
(no convergence as the step shrinks), so that form is not used for the truth.
Tracers: delta18O (moves with every flux, ET included) and chloride (left
behind by ET). The truth runs at the substep (6 h) with 6 h age bins over three
years plus a lumped older bin; the model being fitted uses daily steps and
daily bins, so the fit does not reuse the generator's discretization.
"""
import numpy as np

from resnet.model import Structure, Edge, OUT, INT, ET, LOSS
from resnet.synthetic import forcing
from sas.ages import AgeModel, POWER, YOUNG

TRUE_SAS = {"ET(R0)": (YOUNG, 2.0), "R0->outlet": (YOUNG, 3.5), "R0->R1": (POWER, 1.0),
            "R1->outlet": (POWER, 1.5), "R1->deep loss": (POWER, 1.0)}


def true_omega(label, u):
    kind, k = TRUE_SAS[label]
    u = np.asarray(u, float)
    return u ** k if kind == POWER else 1.0 - (1.0 - u) ** k


def structure(deep_loss=False):
    edges = [Edge(0, ET), Edge(0, OUT), Edge(0, INT, 1), Edge(1, OUT)]
    if deep_loss:
        edges.append(Edge(1, LOSS))
    return Structure(2, tuple(edges))


def kappa(st, cl_et=0.0):
    """columns: delta18O, chloride; cl_et is the fraction of chloride that ET carries away (0: all left behind)"""
    return np.array([[1.0, cl_et if e.kind == ET else 1.0] for e in st.edges])


def _solve(fun, r, s0, h):
    lo, hi = 0.0, max(r, 0.0)
    if hi == 0.0:
        return 0.0
    s = min(max(s0, lo), hi)
    for _ in range(100):
        f, df = fun(s)
        G = s + h * f - r
        if abs(G) < 1e-13 * max(1, r):
            break
        if G > 0:
            hi = s
        else:
            lo = s
        sn = s - G / (1 + h * df)
        s = sn if lo < sn < hi else 0.5 * (lo + hi)
    return s


def flow_truth(P, PET, m=4, S0=(100.0, 150.0), deep_loss=0.0):
    """Backward Euler with m substeps per day. Returns S (T*m+1, 2) and fluxes F (T*m, E)."""
    T = len(P)
    h = 1.0 / m
    E = 5 if deep_loss > 0 else 4
    S = np.zeros((T * m + 1, 2)); S[0] = S0
    F = np.zeros((T * m, E))
    s0, s1 = S0
    for n in range(T):
        pet = PET[n]
        for q in range(m):
            def f0(s):
                e = np.exp(-s / 30.0)
                return (pet * (1 - e) + 50 * (s / 200) ** 3 + 0.02 * s,
                        pet * e / 30 + 150 * s ** 2 / 200 ** 3 + 0.02)
            s0 = _solve(f0, s0 + h * P[n], s0, h)
            perc = 0.02 * s0

            def f1(s):
                s = max(s, 0.0)
                return 0.5 * (s / 100) ** 1.5 + deep_loss * s, 0.75 * (s / 100) ** 0.5 / 100 + deep_loss
            s1 = _solve(f1, s1 + h * perc, s1, h)
            k = n * m + q
            row = [pet * (1 - np.exp(-s0 / 30)), 50 * (s0 / 200) ** 3, perc, 0.5 * (s1 / 100) ** 1.5]
            if deep_loss > 0:
                row.append(deep_loss * s1)
            F[k] = row
            S[k + 1] = (s0, s1)
    return S, F


def tracer_input(T, seed=0):
    rng = np.random.default_rng(seed + 7)
    d = np.arange(T)
    d18 = -8.0 + 3.0 * np.cos(2 * np.pi * (d - 200) / 365.0) + rng.normal(0, 2.0, T)
    cl = 1.0 * np.exp(rng.normal(0, 0.4, T) - 0.08)
    return np.stack([d18, cl], 1)


def make_dataset(n_years=18, seed=0, m=4, age_years=3, deep_loss=0.0, noise=(0.1, 0.03), W0=None, cl_et=0.0):
    """W0 (2,): passive storage per reservoir (mixing volume that no flux law sees); cl_et: chloride
    partition factor of ET."""
    P, PET = forcing(n_years, seed)
    T = len(P)
    st = structure(deep_loss > 0)
    Ssub, Fsub = flow_truth(P, PET, m=m, deep_loss=deep_loss)
    CP = tracer_input(T, seed)
    kinds = [TRUE_SAS[e.label()][0] for e in st.edges]
    par = np.log([TRUE_SAS[e.label()][1] for e in st.edges])
    am = AgeModel(st, kinds, kappa(st, cl_et), K=m * 365 * age_years + 1, h=1.0 / m)
    c0 = np.array([[-8.0, -8.0], [2.5, 2.5]])
    fw = am.forward(par, np.repeat(P, m), np.zeros(2) + [1, 0], Ssub, Fsub, np.repeat(CP, m, axis=0), c0, W0=W0)
    Csub = fw["C"]
    Qsub = Fsub[:, st.edges.index(Edge(0, OUT))] + Fsub[:, st.edges.index(Edge(1, OUT))]
    Qd = Qsub.reshape(T, m).sum(1)
    C = (Qsub[:, None] * Csub).reshape(T, m, 2).sum(1) / np.maximum(Qd, 1e-300)[:, None]
    Q = Qd / m
    rng = np.random.default_rng(seed + 11)
    Cobs = C.copy()
    Cobs[:, 0] += rng.normal(0, noise[0], T)
    Cobs[:, 1] *= np.exp(rng.normal(0, noise[1], T))
    Cobs[Q <= 0] = np.nan
    yr = np.arange(T) // 365
    masks = {"spinup": yr < 5, "train": (yr >= 5) & (yr < 12), "val": (yr >= 12) & (yr < 15), "test": yr >= 15}
    return dict(P=P, PET=PET, CP=CP, Q=Q, C=C, Cobs=Cobs, masks=masks, structure=st,
                S=Ssub[::m], F=Fsub.reshape(T, m, -1).mean(1), Ssub=Ssub, Fsub=Fsub, c0=c0, m=m,
                W0=np.zeros(2) if W0 is None else np.asarray(W0, float), cl_et=cl_et)
