"""Synthetic 'true' watershed: two reservoirs with known nonlinear flux laws.

    soil S0 (mm):  dS0/dt = P - ET(S0) - Qquick(S0) - Perc(S0)
    groundwater S1: dS1/dt = Perc(S0) - Qbase(S1)
    Q = Qquick + Qbase

    ET    = PET * (1 - exp(-S0 / 30))
    Quick = 50 * (S0 / 200)^3
    Perc  = 0.02 * S0
    Base  = 0.5 * (S1 / 100)^1.5

With rise > 0 a return flow (capillary rise) from groundwater to soil is added,
    Rise  = rise * tanh(S1 / 150),
which feeds S0 and drains S1 (two-way exchange between the stores); each implicit
substep is then solved for both stores together (Gauss-Seidel to round-off).

Integrated with 48 backward-Euler substeps per day (effectively the continuous
solution); the daily outputs are interval means, as a gauge would report.
"""
import numpy as np

TRUE_LAWS = {
    "ET(R0)": lambda S, pet=1.0: pet * (1 - np.exp(-S / 30.0)),
    "R0->outlet": lambda S: 50.0 * (S / 200.0) ** 3,
    "R0->R1": lambda S: 0.02 * S,
    "R1->outlet": lambda S: 0.5 * (np.maximum(S, 0) / 100.0) ** 1.5,
}


def forcing(n_years=14, seed=0):
    rng = np.random.default_rng(seed)
    T = 365 * n_years
    d = np.arange(T)
    season = np.cos(2 * np.pi * (d - 200) / 365.0)          # +1 in mid-July
    p_wet = 0.32 - 0.06 * season
    wet = rng.random(T) < p_wet
    P = np.where(wet, rng.gamma(0.8, 12.0, T), 0.0)          # mm/day, ~1100 mm/yr
    PET = np.clip(2.6 + 2.2 * season + rng.normal(0, 0.3, T), 0.1, None)
    return P, PET


def _solve(fun, r, s0, h):
    s = max(s0, 0.0)
    lo, hi = 0.0, max(r, 0.0)
    if hi == 0.0:
        return 0.0
    for _ in range(80):
        f, df = fun(s)
        G = s + h * f - r
        if abs(G) < 1e-12 * max(1, r):
            break
        if G > 0:
            hi = s
        else:
            lo = s
        sn = s - G / (1 + h * df)
        s = sn if lo < sn < hi else 0.5 * (lo + hi)
    return s


def true_laws(rise=0.0, kq=50.0):
    laws = {
        "ET(R0)": lambda S, pet=1.0: pet * (1 - np.exp(-S / 30.0)),
        "R0->outlet": lambda S: kq * (S / 200.0) ** 3,
        "R0->R1": lambda S: 0.02 * S,
        "R1->outlet": lambda S: 0.5 * (np.maximum(S, 0) / 100.0) ** 1.5,
    }
    if rise > 0:
        laws["R1->R0"] = lambda S: rise * np.tanh(np.maximum(S, 0) / 150.0)
    return laws


def simulate_truth(P, PET, substeps=48, S0=(100.0, 150.0), rise=0.0, kq=50.0):
    if rise > 0:
        return _simulate_truth_exchange(P, PET, substeps, S0, rise, kq)
    T = len(P)
    h = 1.0 / substeps
    s0, s1 = S0
    Q = np.zeros(T)
    S = np.zeros((T + 1, 2))
    S[0] = S0
    comp = np.zeros((T, 4))  # ET, quick, perc, base (daily means)
    for n in range(T):
        pet = PET[n]
        acc = np.zeros(4)
        for _ in range(substeps):
            def f0(s):
                e = np.exp(-s / 30.0)
                v = pet * (1 - e) + 50 * (s / 200) ** 3 + 0.02 * s
                dv = pet * e / 30 + 150 * s ** 2 / 200 ** 3 + 0.02
                return v, dv
            s0 = _solve(f0, s0 + h * P[n], s0, h)
            perc = 0.02 * s0

            def f1(s):
                s = max(s, 0.0)
                return 0.5 * (s / 100) ** 1.5, 0.75 * (s / 100) ** 0.5 / 100
            s1 = _solve(f1, s1 + h * perc, s1, h)
            acc += [pet * (1 - np.exp(-s0 / 30)), 50 * (s0 / 200) ** 3, perc, 0.5 * (s1 / 100) ** 1.5]
        comp[n] = acc / substeps
        Q[n] = comp[n, 1] + comp[n, 3]
        S[n + 1] = (s0, s1)
    return Q, S, comp


def _simulate_truth_exchange(P, PET, substeps, S0, rise, kq):
    """Truth with the return flow Rise(S1) from groundwater to soil. Components
    (daily means): ET, quick, perc, base, rise."""
    T = len(P)
    h = 1.0 / substeps
    s0, s1 = S0
    Q = np.zeros(T)
    S = np.zeros((T + 1, 2))
    S[0] = S0
    comp = np.zeros((T, 5))
    rf = lambda s: rise * np.tanh(max(s, 0.0) / 150.0)

    def f1(s):
        s = max(s, 0.0)
        t = np.tanh(s / 150.0)
        return 0.5 * (s / 100) ** 1.5 + rise * t, 0.75 * (s / 100) ** 0.5 / 100 + rise * (1 - t * t) / 150.0

    for n in range(T):
        pet = PET[n]
        acc = np.zeros(5)
        for _ in range(substeps):
            def f0(s):
                e = np.exp(-s / 30.0)
                v = pet * (1 - e) + kq * (s / 200) ** 3 + 0.02 * s
                dv = pet * e / 30 + 3 * kq * s ** 2 / 200 ** 3 + 0.02
                return v, dv
            a0, a1 = s0, s1
            x0, x1 = 0.0, 0.0           # Gauss-Seidel from zero storage (monotone)
            for _ in range(1000):
                y0 = _solve(f0, a0 + h * (P[n] + rf(x1)), x0 if x0 > 0 else a0, h)
                y1 = _solve(f1, a1 + h * 0.02 * y0, x1 if x1 > 0 else a1, h)
                done = abs(y0 - x0) <= 1e-13 * max(1, y0) and abs(y1 - x1) <= 1e-13 * max(1, y1)
                x0, x1 = y0, y1
                if done:
                    break
            s0, s1 = x0, x1
            acc += [pet * (1 - np.exp(-s0 / 30)), kq * (s0 / 200) ** 3, 0.02 * s0, 0.5 * (s1 / 100) ** 1.5, rf(s1)]
        comp[n] = acc / substeps
        Q[n] = comp[n, 1] + comp[n, 3]
        S[n + 1] = (s0, s1)
    return Q, S, comp


def make_dataset(n_years=14, seed=0, noise=0.10, rise=0.0):
    P, PET = forcing(n_years, seed)
    Q, S, comp = simulate_truth(P, PET, rise=rise)
    rng = np.random.default_rng(seed + 1)
    Qobs = Q * np.exp(rng.normal(0, noise, len(Q)) - 0.5 * noise ** 2)
    T = len(P)
    yr = np.arange(T) // 365
    masks = {
        "spinup": yr < 1,
        "train": (yr >= 1) & (yr < 8),
        "val": (yr >= 8) & (yr < 11),
        "test": yr >= 11,
    }
    return dict(P=P, PET=PET, Q=Q, Qobs=Qobs, S=S, comp=comp, masks=masks)
