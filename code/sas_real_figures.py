"""Figures for the real-data HERON-SAS benchmarks: stream tracer series (observed vs fits)
and the learned SAS functions of the best start.

usage: python3 sas_real_figures.py SASDIR OUTPREFIX [tracer index]
"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d, out = sys.argv[1], sys.argv[2]
r = json.load(open(f"{d}/results.json"))
z = np.load(f"{d}/predictions.npz")
t = z["time"].astype("datetime64[D]")
TR = r["args"]["tracers"].split(",")
lw = [f for f in r["fits"] if f["tag"].startswith("learned_W0")]
best = min(lw, key=lambda f: f["train_loss"])
uni = [f for f in r["fits"] if f["tag"] == "uniform_W0"][0]
plt.rcParams.update({"font.size": 8})
fig, axes = plt.subplots(len(TR), 1, figsize=(7.2, 2.2 * len(TR)), squeeze=False)
a, b_, c, e = (np.datetime64(x) for x in (r["args"]["tracer_split"].split(",") if r["args"]["tracer_split"] else
              [f"{int(y)}-01-01" for y in np.load(r["args"]["data"])["split"]]))
for k, tr in enumerate(TR):
    ax = axes[k, 0]
    m = t >= a
    ax.plot(t[m], z[best["tag"]][m, k], color="#1f5fa8", lw=0.9, label=f"learned SAS + W0 (test NSE {best['skill']['test'][tr]:.2f})")
    ax.plot(t[m], z["uniform_W0"][m, k], color="#999999", lw=0.9, label=f"well mixed + W0 (test NSE {uni['skill']['test'][tr]:.2f})")
    ok = m & np.isfinite(z["Cobs"][:, k])
    ax.plot(t[ok], z["Cobs"][ok, k], "o", ms=2.5, color="k", label="observed")
    for x in (b_, c):
        ax.axvline(x, color="k", lw=0.5, ls=":")
    ax.set_ylabel({"d18O": "stream δ18O (‰)", "d18O_tf": "stream δ18O (‰)", "Cl": "stream Cl (mg/L)"}.get(tr, tr))
    ax.legend(frameon=False, fontsize=7, loc="best")
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(out + "_series.png", dpi=200)
u = np.linspace(0, 1, 101)
fig, ax = plt.subplots(figsize=(3.5, 2.8))
for lab, om in best["omega"].items():
    ax.plot(u, om, lw=1.2, label=lab)
ax.plot(u, u, "k:", lw=0.8, label="uniform")
ax.set_xlabel("age rank u = S_T / (S + W0)")
ax.set_ylabel("SAS Ω(u)")
ax.legend(frameon=False, fontsize=7)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(out + "_sas.png", dpi=200)
print(best["tag"], best["W0"], best.get("offset"), best.get("kappa_et"), best.get("input_factor"))
