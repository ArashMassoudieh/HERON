"""AIC and BIC of the Lower Hafren tracer fits (training samples).
Likelihood: independent Gaussian errors with one unknown variance per tracer, so -2 ln L = sum_r n_r ln(SSE_r / n_r) + const.
p counts the fitted tracer parameters plus the two variances. AICc is the small-sample form. Weekly residuals are autocorrelated, so
the effective n is smaller; 'rho' is the lag-1 autocorrelation of the residuals and the last column repeats dBIC with
n_eff = n (1 - rho) / (1 + rho) in both the likelihood and the penalty.
usage (repository root): python3 code/aic_real.py OUT.json"""
import json, sys
import numpy as np
P = "results/plynlimon/"; out = {}
def rows(split):
    s2 = split == 2
    L = [("Gamma LPM, steady", "lpm_split2" if s2 else "lpm", "lpm_gamma_steady", 4), ("Gamma LPM, flow-weighted", "lpm_split2" if s2 else "lpm", "lpm_gamma_flow", 4), ("Exponential LPM, steady", "lpm_split2" if s2 else "lpm", "lpm_exp_steady", 3),
         ("Fully mixed + W0", "sas_split2_uniform" if s2 else "sas_uniform8", "uniform_W0_", 5), ("Learned SAS", "sas_split2_learned" if s2 else "sas_learned8", "learned_W0_", 53)]
    return L if s2 else L[:4] + [("Power-law SAS", "sas_powerlaw", "powerlaw_W0_", 9), ("Gamma SAS", "sas_gamma", "gamma_W0_", 13)] + L[4:]
for split in (1, 2):
    z = np.load(P + ("sas_split2_uniform" if split == 2 else "sas_uniform8") + "/predictions.npz"); Co = z["Cobs"]; t = z["time"].astype("datetime64[D]")
    a, b = ("2007-01-01", "2009-04-01") if split == 2 else ("2005-01-01", "2007-07-01"); m = (t >= np.datetime64(a)) & (t < np.datetime64(b))
    n = np.isfinite(Co[m]).sum(0); var = np.array([np.nanvar(Co[m, r]) for r in range(2)]); R = []
    for name, d, tag, k in rows(split):
        F = [f for f in json.load(open(P + d + "/results.json"))["fits"] if f["tag"].startswith(tag)]
        for kind, f in (("lowest training loss", min(F, key=lambda f: f["train_loss"])), ("best validation", max(F, key=lambda f: sum(f["skill"]["val"].values())))):
            q = 1 - np.array([f["skill"]["train"][x] for x in ("Cl", "d18O")]); p = k + 2; N = n.sum()
            rho = np.full(2, np.nan); pz = P + d + "/predictions.npz"
            try:
                C = np.load(pz)[f["tag"]]; e = [(C[m, r] - Co[m, r])[np.isfinite(Co[m, r])] for r in range(2)]; rho = np.array([np.corrcoef(x[1:], x[:-1])[0, 1] for x in e])
            except Exception: pass
            ll = np.sum(n * np.log(q * var)); R.append(dict(model=name, which=kind, tag=f["tag"], p=p, n=int(N), m2lnL=ll, AIC=ll + 2 * p, AICc=ll + 2 * p * N / (N - p - 1), BIC=ll + p * np.log(N), rho=rho.tolist(), q=q.tolist()))
    r0 = np.nanmean([r["rho"] for r in R], axis=0); ne = n * (1 - r0) / (1 + r0)
    for r in R: r["BIC_eff"] = float(np.sum(ne * np.log(np.array(r["q"]) * var)) + r["p"] * np.log(ne.sum()))
    print(f"split {split}: n Cl/d18O {n.tolist()}, mean residual lag-1 rho {np.round(r0, 2).tolist()}, n_eff {np.round(ne).tolist()}")
    for w in ("lowest training loss", "best validation"):
        S = [r for r in R if r["which"] == w]; mn = {k: min(r[k] for r in S) for k in ("AIC", "AICc", "BIC", "BIC_eff")}; print("  " + w)
        for r in S: print("   %-26s p %2d  -2lnL %.1f" % (r["model"], r["p"], r["m2lnL"]), {"d" + k: round(r[k] - mn[k], 1) for k in mn}, "rho", np.round(r["rho"], 2).tolist(), r["tag"])
    out[f"split{split}"] = R
json.dump(out, open(sys.argv[1], "w"), indent=1)
