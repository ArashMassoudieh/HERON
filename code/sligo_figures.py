"""Figures and LaTeX section for the Sligo Creek application.
usage: python3 sligo_figures.py RESULTS_DIR(results/sligo) DATA.npz LATEX_DIR"""
import json, os, pickle, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from resnet.model import ReservoirNet, Config, edge_flux, nse
from resnet.growth import evaluate
from sligo_dataset import load_sligo

R, D, LX = sys.argv[1:4]
FIG = os.path.join(LX, "figures"); os.makedirs(FIG, exist_ok=True)
res = pickle.load(open(os.path.join(R, "results.pkl"), "rb"))
js = json.load(open(os.path.join(R, "results.json")))
a = js["args"]
data = load_sligo(D)
cfg = Config(scheme="implicit", substeps=a["substeps"], s_ref=a["s_ref"], q_ref=a["q_ref"])
final = res["final"]; m1 = res["models"]["M1"]
_, Qf, Sf, Ff = evaluate(final["structure"], cfg, data, final["theta"])
_, Q1, _, _ = evaluate(m1["structure"], cfg, data, m1["theta"])
t = data["time"]; Qo = np.where(data["masks"]["train"] | data["masks"]["val"] | data["masks"]["test"], data["Qobs"], np.nan)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
te = data["masks"]["test"] | ((t >= np.datetime64("2018-01-01")) & (t < np.datetime64("2019-01-01")))

# hydrograph, test year (daily means for readability) + one event hourly
fig, ax = plt.subplots(2, 1, figsize=(7.2, 5.2))
idx = np.where(te)[0]
nd = len(idx) // 24
def dm(x): return np.nanmean(x[idx[:nd * 24]].reshape(nd, 24), 1)
days = np.arange(nd)
ax[0].plot(days, dm(Qo), color="#222", lw=1.0, label="observed")
ax[0].plot(days, dm(Q1), color="#d1495b", lw=0.8, label=f"one storage (test NSE {m1['metrics']['test']['nse']:.2f})")
ax[0].plot(days, dm(Qf), color="#00798c", lw=0.8, ls="--", label=f"selected (test NSE {final['metrics']['test']['nse']:.2f})")
ax[0].set_yscale("log"); ax[0].set_ylabel("daily mean Q (mm/h)"); ax[0].set_xlabel("day of 2018 (test)")
ax[0].legend(frameon=False, fontsize=7.5)
# biggest event
k = idx[np.nanargmax(Qo[idx])]
w = slice(k - 48, k + 96)
hrs = np.arange(-48, 96)
ax2 = ax[1].twinx()
ax2.bar(hrs, data["P"][w], color="#5b8bd6", width=1.0, alpha=0.6); ax2.invert_yaxis(); ax2.set_ylabel("P (mm/h)")
ax[1].plot(hrs, Qo[w], color="#222", lw=1.2, label="observed")
ax[1].plot(hrs, Q1[w], color="#d1495b", lw=0.9, label="one storage")
ax[1].plot(hrs, Qf[w], color="#00798c", lw=0.9, ls="--", label="selected")
ax[1].set_xlabel(f"hours from peak ({str(t[k])[:13]} UTC)"); ax[1].set_ylabel("Q (mm/h)")
ax[1].legend(frameon=False, fontsize=7.5, loc="center right")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "sligo_hydrograph.pdf")); plt.close(fig)

# learned laws
edges = final["structure"].edges
mf = ReservoirNet(final["structure"], cfg); th = mf.split(final["theta"]); rain_share = mf.rain_b(final["theta"])[0]
n = len(edges)
fig, axs = plt.subplots(1, n, figsize=(1.9 * n, 2.4)); axs = np.atleast_1d(axs)
ann = {}
for j, e in enumerate(edges):
    s_obs = Sf[:, e.src]
    lo, hi = np.percentile(s_obs, [0.5, 99.5])
    s = np.linspace(0, hi * 1.1, 200)
    f = edge_flux(th[j], e.kind, s, np.ones_like(s), cfg)[0]
    axs[j].plot(s, f, color="#00798c", lw=1.6)
    axs[j].axvspan(lo, hi, color="#ccc", alpha=0.35, lw=0)
    axs[j].set_title(e.label() + (" (per unit PET)" if e.kind == "et" else ""), fontsize=8)
    axs[j].set_xlabel(f"S{e.src} (mm)")
    ann[e.label()] = 8760 * float(Ff[data["masks"]["train"] | data["masks"]["val"] | data["masks"]["test"], j].mean())
axs[0].set_ylabel("flux (mm/h)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "sligo_fluxes.pdf")); plt.close(fig)

# storages
N = final["structure"].n_res
fig, axs = plt.subplots(N, 1, figsize=(7.2, 1.6 * N), sharex=True); axs = np.atleast_1d(axs)
sel = t >= np.datetime64("2015-01-01")
for i in range(N):
    axs[i].plot(t[sel], Sf[sel, i], color="#00798c", lw=0.6); axs[i].set_ylabel(f"S{i} (mm)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "sligo_storages.pdf")); plt.close(fig)

# LaTeX
f3 = lambda x: f"{x:.3f}"
L = [r"""\section{Application to Sligo Creek}\label{sec:sligo}
\subsection{Data}
Hourly data for USGS 01650800 (Sligo Creek near Takoma Park, MD; 16.74\,km$^2$, 14 sub-catchments of the
Sligo Creek OpenHydroQual model): AORC precipitation (area-weighted basin mean), gridMET reference ET
(daily, spread evenly over 24 hours) and USGS discharge (hourly mean of instantaneous values, converted to
runoff depth). The split is the one of the HydroPINN one-hour benchmark: spin-up October 2012 to December
2014 (not scored), training 2015--2016, validation 2017, test 2018. Hours without discharge are left out of
the loss and the scores. The model runs in pure simulation: it never sees observed discharge, only rain and
PET. Implicit scheme, $\Delta t = 1$\,h, %d substep(s), $s_{\mathrm{ref}}=%g$\,mm, $q_{\mathrm{ref}}=%g$\,mm\,h$^{-1}$,
%d starts per model, threshold $\delta=%.3f$.
""" % (a["substeps"], a["s_ref"], a["q_ref"], a["starts"], a["delta"])]
L.append(r"""\subsection{Growth}
\begin{table}[h]\centering\small
\begin{tabular}{llcccc}\toprule
step & model / candidate & train NSE & val NSE & test NSE & decision\\\midrule
""")
hist = js["history"]; h0 = hist[0]
L.append(f"0 & M1: one storage & {f3(h0['metrics']['train']['nse'])} & {f3(h0['metrics']['val']['nse'])} & {f3(h0['metrics']['test']['nse'])} & start\\\\\n")
for h in hist[1:]:
    for c in sorted(h["candidates"], key=lambda c: -c["metrics"]["val"]["nse"]):
        dec = ("\\textbf{accept}" if h["accepted"] else "best, rejected (stop)") if c["tag"] == h["best_candidate"] else ""
        L.append(f"{h['step']} & {c['tag']} & {f3(c['metrics']['train']['nse'])} & {f3(c['metrics']['val']['nse'])} & {f3(c['metrics']['test']['nse'])} & {dec}\\\\\n")
    L.append("\\midrule\n")
L[-1] = ""
fm = final["metrics"]
L.append(r"""\bottomrule\end{tabular}\caption{Growth path on Sligo Creek (hourly NSE).}\label{tab:sligo-growth}\end{table}
The selected structure is \emph{%s}. Its test-period (2018) scores are NSE %s, KGE %s, RMSE %.4f\,mm\,h$^{-1}$
and PBIAS %+.1f\%%. Mean annual fluxes over 2015--2018 (mm\,yr$^{-1}$): %s. Rain shares: %s.
Fitting the same structure from cold starts gives test NSE %s with the implicit scheme and %s with the
explicit scheme (both $\Delta t=1$\,h).
""" % (final["structure"].describe().replace("->", r"$\to$"), f3(fm["test"]["nse"]), f3(fm["test"]["kge"]),
       fm["test"]["rmse"], fm["test"]["pbias"], ", ".join(f"{k.replace('->', '$\\to$')} {v:.0f}" for k, v in ann.items()),
       ", ".join(f"$S_{i}$ {100*b:.0f}\\%" for i, b in enumerate(rain_share) if b > 0),
       f3(js["scheme_comparison"]["implicit"]["metrics"]["test"]["nse"]), f3(js["scheme_comparison"]["explicit"]["metrics"]["test"]["nse"])))
L.append(r"""\paragraph{Reading the selected structure.} Rain is split between a small, fast store $S_0$ (a few mm;
it carries ET, quickflow and a large ``deep loss'') and a slower store $S_1$ (tens of mm) that produces the
recession and baseflow. Three caveats matter. (i) ET and the deep loss are both sinks that never reach the
gage, and outlet discharge alone hardly separates them: the fit puts most of the non-runoff water into the
loss and very little into ET, which is not physically credible. An ET constraint (an ET product, or a
penalty tying long-term ET to the Budyko or Zhang curve) is needed before the internal partition can be
interpreted; the hydrograph fit does not depend on it. (ii) The objective is non-convex. In an earlier
run without the parallel-store move, the one-storage model reached test NSE 0.70; in this run its best start
reached 0.41. More starts, or warm starts from a calibrated conceptual model, would make the early steps more
reliable. (iii) The explicit scheme fails here: with the same structure and starts it reaches test NSE %s
and goes negative in %d storage-steps, against %s and none for the implicit scheme.
""" % (f3(js["scheme_comparison"]["explicit"]["metrics"]["test"]["nse"]), js["scheme_comparison"]["explicit"]["metrics"]["n_negative_storage"],
       f3(js["scheme_comparison"]["implicit"]["metrics"]["test"]["nse"])))
L.append(r"""\begin{figure}[h]\centering\includegraphics[width=\linewidth]{figures/sligo_hydrograph.pdf}
\caption{Sligo Creek, test year 2018. Top: daily means of the hourly simulation. Bottom: the largest event, hourly.}
\label{fig:sligo-hydro}\end{figure}
\begin{figure}[h]\centering\includegraphics[width=\linewidth]{figures/sligo_fluxes.pdf}
\caption{Learned storage--flux laws for Sligo Creek; shading marks the storage range visited.}
\label{fig:sligo-flux}\end{figure}
\begin{figure}[h]\centering\includegraphics[width=\linewidth]{figures/sligo_storages.pdf}
\caption{Simulated storages, 2015--2018.}\label{fig:sligo-storage}\end{figure}
""")
L.append(r"""\subsection{Comparison with the HydroPINN models}
Table~\ref{tab:sligo-cmp} lists the recorded 2018 test scores of the HydroPINN matched one-hour causal
forecast study (\texttt{experiments/gistohq\_sligo/ALL\_METHOD\_FORECAST\_RESULTS\_2018.md}; same train,
validation and test years). The comparison is \emph{not} like for like, in two ways that both favour the
HydroPINN models: they forecast one hour ahead and their inputs include the observed discharge up to the
forecast origin, while the reservoir network is a pure simulation; and their rain input (the GIStoOHQ
package) differs from the AORC basin mean used here.
\begin{table}[h]\centering\small
\begin{tabular}{lccccl}\toprule
model & val NSE & test NSE & test KGE & test PBIAS (\%) & uses observed Q?\\\midrule
""")
bench = [("FFN direct-log-Q", .331537, .416321, .275295, -26.305), ("FFN persistence log-residual", .614729, .572354, .518218, -15.979),
         ("LSTM direct-log-Q", .342984, .468602, .336355, -24.785), ("LSTM persistence log-residual", .534460, .513005, .411137, -20.164),
         ("FFN physical log-residual (``FFN-PINN'')", -.008159, .052661, .468143, -15.751),
         ("LSTM physical log-residual (``LSTM-PINN'')", .130851, .289318, .370459, -20.275),
         ("Fixed two-reservoir model (``PINN'')", -4.320727, -4.058273, -1.252802, 176.172),
         ("One-hour persistence", .549940, .535058, .767526, -.034)]
for nm, v, te_, k, pb in bench:
    uses = "no" if nm.startswith("Fixed") else "yes"
    L.append(f"{nm} & {v:.3f} & {te_:.3f} & {k:.3f} & {pb:+.1f} & {uses}\\\\\n")
L.append(f"\\midrule Reservoir network, one storage (M1) & {f3(m1['metrics']['val']['nse'])} & {f3(m1['metrics']['test']['nse'])} & {f3(m1['metrics']['test']['kge'])} & {m1['metrics']['test']['pbias']:+.1f} & no\\\\\n")
L.append(f"Reservoir network, selected & {f3(fm['val']['nse'])} & {f3(fm['test']['nse'])} & {f3(fm['test']['kge'])} & {fm['test']['pbias']:+.1f} & no\\\\\n")
L.append(r"""\bottomrule\end{tabular}
\caption{Sligo Creek, hourly, test year 2018. HydroPINN rows are three-seed means as recorded; RMSE is not
recorded there.}\label{tab:sligo-cmp}\end{table}
""")
open(os.path.join(LX, "sligo_section.tex"), "w").write("".join(L))
print(json.dumps(dict(final=final["structure"].describe(), test=fm["test"], val=fm["val"], annual=ann, rain_share=rain_share.tolist(),
                      m1_test=m1["metrics"]["test"], scheme=js["scheme_comparison"]), indent=1))
