"""Forward-only comparison of explicit and implicit Euler with the TRUE flux
laws, for the synthetic basin and for a 'flashy' variant whose quickflow
reservoir drains 10x faster (stiff at a daily step)."""
import json, sys
import numpy as np
from resnet.synthetic import forcing

def laws(kq):
    f0 = lambda s, pet: (pet*(1-np.exp(-s/30)) + kq*(s/200)**3 + 0.02*s,
                         pet*np.exp(-s/30)/30 + 3*kq*s**2/200**3 + 0.02)
    f1 = lambda s: (0.5*(max(s,0)/100)**1.5, 0.75*(max(s,0)/100)**0.5/100)
    q = lambda s0, s1: kq*(s0/200)**3 + 0.5*(max(s1,0)/100)**1.5
    return f0, f1, q

def run(P, PET, kq, scheme, sub):
    f0, f1, qf = laws(kq); h = 1.0/sub; s0, s1 = 50.0, 150.0
    Q = np.zeros(len(P)); neg = 0; smin = np.inf
    for n in range(len(P)):
        acc = 0.0
        for _ in range(sub):
            if scheme == "explicit":
                v0, _ = f0(s0, PET[n]); perc = 0.02*s0; v1, _ = f1(s1)
                q = kq*(s0/200)**3 + v1
                s0, s1 = s0 + h*(P[n] - v0), s1 + h*(perc - v1)
            else:
                r = s0 + h*P[n]; s = s0
                lo, hi = 0.0, r
                for _ in range(60):
                    v, dv = f0(s, PET[n]); G = s + h*v - r
                    if abs(G) < 1e-12*max(1,r): break
                    lo, hi = (lo, s) if G > 0 else (s, hi)
                    sn = s - G/(1+h*dv); s = sn if lo < sn < hi else 0.5*(lo+hi)
                s0 = s; r = s1 + h*0.02*s0; s = s1; lo, hi = 0.0, r
                for _ in range(60):
                    v, dv = f1(s); G = s + h*v - r
                    if abs(G) < 1e-12*max(1,r): break
                    lo, hi = (lo, s) if G > 0 else (s, hi)
                    sn = s - G/(1+h*dv); s = sn if lo < sn < hi else 0.5*(lo+hi)
                s1 = s; q = qf(s0, s1)
            if not np.isfinite(s0) or abs(s0) > 1e6:
                return None, neg, smin
            neg += (s0 < 0) + (s1 < 0); smin = min(smin, s0, s1)
            acc += q
        Q[n] = acc/sub
    return Q, neg, smin

P, PET = forcing(6, 0)
out = {}
for name, kq in [("synthetic basin (quickflow 50 (S/200)^3)", 50.0), ("flashy variant (quickflow 500 (S/200)^3)", 500.0)]:
    ref, _, _ = run(P, PET, kq, "implicit", 480)
    rows = {}
    for scheme in ["explicit", "implicit"]:
        for sub, lab in [(1, "1 day"), (4, "6 h"), (24, "1 h")]:
            Q, neg, smin = run(P, PET, kq, scheme, sub)
            if Q is None:
                rows[f"{scheme}, dt={lab}"] = dict(status="diverged", negative_storage_steps=int(neg))
            else:
                e = Q - ref
                rows[f"{scheme}, dt={lab}"] = dict(nse_vs_reference=float(1 - (e**2).sum()/((ref-ref.mean())**2).sum()),
                    volume_error_pct=float(100*e.sum()/ref.sum()), negative_storage_steps=int(neg), min_storage=float(smin))
            print(name, scheme, lab, rows[f"{scheme}, dt={lab}"])
    out[name] = rows
json.dump(out, open(sys.argv[1], "w"), indent=1)
