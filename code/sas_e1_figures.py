"""Figures for E1 of the HERON-SAS synthetic test.

usage: python3 sas_e1_figures.py RESULTS_DIR OUT_DIR
  RESULTS_DIR holds results.json, predictions.npz and data.npz from run_sas_e1.py.
Writes sas_e1_omega.png (true vs fitted SAS per flux) and sas_e1_tracers.png
(stream delta18O and chloride over the test years).
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sas.ages import AgeModel, LEARNED, POWER, YOUNG
from sas.truth import structure, kappa, TRUE_SAS, true_omega

rd, od = sys.argv[1], sys.argv[2]
os.makedirs(od, exist_ok=True)
res = json.load(open(os.path.join(rd, "results.json")))
pr = np.load(os.path.join(rd, "predictions.npz"))
d = np.load(os.path.join(rd, "data.npz"), allow_pickle=True)
masks = d["masks"].item()
st = structure(False)
K, H = res["args"]["K"], res["args"]["H"]
fits = {f["tag"]: f for f in res["fits"]}
best = res["best_learned"]

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                     "legend.frameon": False, "axes.titlelocation": "left"})
C_TRUE, C_LEARN, C_POW, C_UNI = "black", "#1f5fbf", "#d08a00", "#8a8a8a"

# --- SAS functions ---------------------------------------------------------
u = np.linspace(0, 1, 401)
aL = AgeModel(st, [LEARNED] * 4, kappa(st), K=K, H=H)
aP = AgeModel(st, [TRUE_SAS[e.label()][0] for e in st.edges], kappa(st), K=K)
names = {"ET(R0)": "ET from soil", "R0->outlet": "Quickflow", "R0->R1": "Percolation", "R1->outlet": "Baseflow"}
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.0), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.08, hspace=0.25))
axs = axs.ravel()
for j, e in enumerate(st.edges):
    lab = e.label(); ax = axs[j]
    kind, kt = TRUE_SAS[lab]
    form = f"$u^{{{kt:g}}}$" if kind == POWER else f"$1-(1-u)^{{{kt:g}}}$"
    ax.plot(u, u, color=C_UNI, lw=0.8, ls=":")
    ax.plot(u, true_omega(lab, u), color=C_TRUE, lw=2.2, label="true")
    for tag, f in fits.items():
        if tag.startswith("learned") and tag != best:
            ax.plot(u, aL.omega(np.array(f["params"]), j, u), color=C_LEARN, lw=0.6, alpha=0.35)
    ax.plot(u, aL.omega(np.array(fits[best]["params"]), j, u), color=C_LEARN, lw=1.4, ls="--", label="learned (best)")
    ax.plot(u, aP.omega(np.array(fits["family"]["params"]), j, u), color=C_POW, lw=1.2, ls="-.", label="true family, fitted")
    ax.set_title(f"{names[lab]}: true {form}")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.04)
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
for ax in axs[2:]:
    ax.set_xlabel("Age rank of storage, u")
for ax in axs[::2]:
    ax.set_ylabel("Fraction of flux younger, Ω(u)")
axs[3].legend(loc="upper left", handlelength=2.2)
axs[0].text(0.62, 0.42, "uniform", color=C_UNI, fontsize=7, rotation=35)
fig.savefig(os.path.join(od, "sas_e1_omega.png"))
plt.close(fig)

# --- tracer series, test years --------------------------------------------
m = masks["test"]
t = np.flatnonzero(m) / 365.0
Co = d["Cobs"]
fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.2), sharex=True, gridspec_kw=dict(hspace=0.3))
for r, (ax, lab, unit) in enumerate(zip(axs, ("Stream δ¹⁸O", "Stream chloride"), ("‰", "mg/L"))):
    ax.plot(t, Co[m, r], ".", ms=1.6, color="#555555", label="synthetic observations")
    ax.plot(t, pr["uniform"][m, r], color=C_UNI, lw=0.8, label="uniform SAS")
    ax.plot(t, pr[best][m, r], color=C_LEARN, lw=1.0, label="learned SAS")
    nl = fits[best]["skill"]["test"][("d18O", "Cl")[r]]
    nu = res["uniform"]["test"][("d18O", "Cl")[r]]
    ax.set_ylabel(f"{lab} ({unit})")
    ax.set_title(f"{lab}, test years: NSE {nl:.2f} learned, {nu:.2f} uniform", fontsize=9)
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, markerscale=4, bbox_to_anchor=(0.5, -0.09))
axs[1].set_xlabel("Year of the synthetic record")
fig.savefig(os.path.join(od, "sas_e1_tracers.png"))
plt.close(fig)
print("figures written to", od)
