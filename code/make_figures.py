"""Figures and the LaTeX results section from results/*.json and results.pkl.
usage: python3 make_figures.py RESULTS_DIR LATEX_DIR"""
import json, os, sys
import numpy as np
_tex = lambda k: k.replace("->", "$\\to$")   # LaTeX arrow; kept out of the f-strings below (Python < 3.12)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from resnet.model import ReservoirNet, Config, nse
from resnet.store import load_results
from resnet.synthetic import make_dataset, TRUE_LAWS
from resnet.growth import evaluate

R, LX = sys.argv[1], sys.argv[2]
RUN = sys.argv[3] if len(sys.argv) > 3 else "synthetic"
FIG = os.path.join(LX, "figures"); os.makedirs(FIG, exist_ok=True)
res = load_results(os.path.join(R, RUN))
js = json.load(open(os.path.join(R, RUN, "results.json")))
gc = json.load(open(os.path.join(R, "gradcheck.json")))
sd = json.load(open(os.path.join(R, "scheme_demo.json")))
data = make_dataset()
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C = {"truth": "#222222", "obs": "#9a9a9a", "m1": "#d1495b", "final": "#00798c", "expl": "#edae49"}

final = res["final"]; SUB = js["args"].get("substeps", 1); cfg = Config(scheme="implicit", substeps=SUB)
_, Qf, Sf, Ff = evaluate(final["structure"], cfg, data, final["theta"])
m1 = res["models"]["M1"]
_, Q1, S1, _ = evaluate(m1["structure"], cfg, data, m1["theta"])
T = len(data["P"]); days = np.arange(T)

# ---- Fig 1: hydrographs (first test year)
a, b = 11 * 365, 12 * 365
fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True, gridspec_kw=dict(height_ratios=[1, 3]))
ax[0].bar(days[a:b] - a, data["P"][a:b], color="#5b8bd6", width=1.0)
ax[0].invert_yaxis(); ax[0].set_ylabel("P (mm/d)")
ax[1].plot(days[a:b] - a, data["Qobs"][a:b], ".", ms=2.5, color=C["obs"], label="observed (truth + 10% noise)")
ax[1].plot(days[a:b] - a, data["Q"][a:b], color=C["truth"], lw=1.2, label="true Q")
ax[1].plot(days[a:b] - a, Q1[a:b], color=C["m1"], lw=1.0, label=f"M1, one storage (test NSE {m1['metrics']['test']['nse']:.3f})")
ax[1].plot(days[a:b] - a, Qf[a:b], color=C["final"], lw=1.0, ls="--", label=f"selected model (test NSE {final['metrics']['test']['nse']:.3f})")
ax[1].set_yscale("log"); ax[1].set_ylabel("Q (mm/d)"); ax[1].set_xlabel("day of first test year")
ax[1].legend(frameon=False, fontsize=7.5, loc="upper right")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "hydrograph.pdf")); plt.close(fig)

# ---- Fig 2: flux recovery
edges = final["structure"].edges
th = final["theta"].reshape(len(edges), -1)
from resnet.model import edge_flux
Strue = data["S"][1:]
flux_err = {}
n = len(edges)
fig, axs = plt.subplots(1, n, figsize=(1.9 * n, 2.4))
for j, e in enumerate(edges):
    lab = e.label(); ax = axs[j]
    src_learned = Sf[:, e.src]
    lo, hi = np.percentile(src_learned, [0.5, 99.5])
    s = np.linspace(0, hi * 1.15, 200)
    pet = np.ones_like(s)
    f_l = edge_flux(th[j], e.kind, s, pet, cfg)[0]
    ax.plot(s, f_l, color=C["final"], lw=1.6, label="learned")
    if lab in TRUE_LAWS and final["structure"].n_res <= 2:
        tr = TRUE_LAWS[lab]
        f_t = tr(s, 1.0) if lab.startswith("ET") else tr(s)
        ax.plot(s, f_t, color=C["truth"], lw=1.0, ls="--", label="true")
        ts = Strue[:, e.src]
        tlo, thi = np.percentile(ts, [0.5, 99.5])
        ax.axvspan(tlo, thi, color="#cccccc", alpha=0.35, lw=0)
        sv = np.linspace(tlo, thi, 200)
        fl = edge_flux(th[j], e.kind, sv, np.ones_like(sv), cfg)[0]
        ft = tr(sv, 1.0) if lab.startswith("ET") else tr(sv)
        flux_err[lab] = float(np.sqrt(np.mean((fl - ft) ** 2)) / (np.ptp(ft) + 1e-12))
        off = Strue[365:, e.src].mean() - Sf[365:, e.src].mean()
        if abs(off) > 5:
            ss = np.linspace(max(0, -off), hi * 1.15, 200)
            ax.plot(ss + off, edge_flux(th[j], e.kind, ss, np.ones_like(ss), cfg)[0], color=C["final"], lw=1.0, ls=":",
                    label=f"learned, shifted {off:+.0f} mm")
            ax.legend(frameon=False, fontsize=6.5)
    ax.set_title(lab + (" (per unit PET)" if lab.startswith("ET") else ""), fontsize=8)
    ax.set_xlabel(f"S{e.src} (mm)")
    if j == 0:
        ax.set_ylabel("flux (mm/d)"); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "flux_recovery.pdf")); plt.close(fig)

COMP = {"ET(R0)": 0, "R0->outlet": 1, "R0->R1": 2, "R1->outlet": 3}
flux_series = {}
if final["structure"].n_res <= 2:
    for j, e in enumerate(edges):
        if e.label() in COMP:
            tr = data["comp"][365:, COMP[e.label()]]
            flux_series[e.label()] = dict(nse=float(nse(Ff[365:, j], tr)), mean_learned=float(Ff[365:, j].mean()), mean_true=float(tr.mean()))

# ---- Fig 3: storages
fig, axs = plt.subplots(final["structure"].n_res, 1, figsize=(7.2, 1.8 * final["structure"].n_res), sharex=True)
axs = np.atleast_1d(axs)
storage_corr = {}
for i in range(final["structure"].n_res):
    axs[i].plot(days / 365, Sf[:, i], color=C["final"], lw=0.8, label="learned")
    if i < 2:
        axs[i].plot(days / 365, Strue[:, i], color=C["truth"], lw=0.8, ls="--", label="true")
        storage_corr[f"S{i}"] = dict(r=float(np.corrcoef(Sf[365:, i], Strue[365:, i])[0, 1]),
                                     mean_learned=float(Sf[365:, i].mean()), mean_true=float(Strue[365:, i].mean()))
    axs[i].set_ylabel(f"S{i} (mm)")
    for x in (1, 8, 11):
        axs[i].axvline(x, color="#999", lw=0.6, ls=":")
axs[0].legend(frameon=False, fontsize=7, ncol=2)
axs[0].text(4.5, axs[0].get_ylim()[1], "train", ha="center", va="bottom", fontsize=7)
axs[0].text(9.5, axs[0].get_ylim()[1], "validation", ha="center", va="bottom", fontsize=7)
axs[0].text(12.5, axs[0].get_ylim()[1], "test", ha="center", va="bottom", fontsize=7)
axs[-1].set_xlabel("year")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "storages.pdf")); plt.close(fig)

# ---- Fig 4: growth path
hist = js["history"]
fig, ax = plt.subplots(figsize=(5.6, 3.0))
ax.plot([0], [hist[0]["metrics"]["val"]["nse"]], "o", color=C["m1"])
ax.annotate("M1", (0, hist[0]["metrics"]["val"]["nse"]), textcoords="offset points", xytext=(6, -3), fontsize=7)
chosen = [hist[0]["metrics"]["val"]["nse"]]
for h in hist[1:]:
    for c in h["candidates"]:
        v = c["metrics"]["val"]["nse"]
        best = c["tag"] == h["best_candidate"]
        ax.plot([h["step"]], [v], "o", ms=5 if best else 3.5,
                color=(C["final"] if h["accepted"] else "#777") if best else "#bbbbbb")
        k_ = sorted(h["candidates"], key=lambda c: -c["metrics"]["val"]["nse"]).index(c)
        ax.annotate(f'{c["tag"]} ({v:.4f})', (h["step"], v), textcoords="offset points", xytext=(8, 4 - 9 * k_), fontsize=6.5,
                    arrowprops=dict(arrowstyle="-", lw=0.3, color="#999") if k_ else None)
    if h["accepted"]:
        chosen.append(max(c["metrics"]["val"]["nse"] for c in h["candidates"]))
ax.plot(range(len(chosen)), chosen, color=C["final"], lw=1)
ax.axhline(js["noise_ceiling"]["val"], color="#444", ls=":", lw=0.8)
ax.text(0.02, js["noise_ceiling"]["val"], " NSE of true Q vs noisy obs (ceiling)", fontsize=6.5, va="bottom", transform=ax.get_yaxis_transform())
ax.set_xticks(range(len(hist))); ax.set_xlabel("growth step"); ax.set_ylabel("validation NSE")
ax.set_xlim(-0.3, len(hist) - 0.2)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "growth.pdf")); plt.close(fig)

# ---- LaTeX results section
def f3(x): return f"{x:.3f}"
L = []
L.append(r"""\subsection{Set-up}
The true watershed has two storages (Figure~\ref{fig:net}): a soil store $S_0$ with
$\mathrm{ET}=\mathrm{PET}\,(1-e^{-S_0/30})$, quickflow $50\,(S_0/200)^3$ and percolation $0.02\,S_0$,
and a groundwater store $S_1$ with baseflow $0.5\,(S_1/100)^{1.5}$ (mm, mm\,d$^{-1}$). Daily rainfall
(occurrence and gamma depths, about 1140\,mm\,yr$^{-1}$) and seasonal PET (about 950\,mm\,yr$^{-1}$) drive
14 years of truth, integrated with 48 backward-Euler substeps per day, and daily mean discharge is
corrupted with 10\%% multiplicative log-normal noise. Year 1 is spin-up, years 2--8 train, 9--11
validation and 12--14 test. Every flux network has $H=4$ hidden units (12 parameters). Fits use
L-BFGS-B with the adjoint gradient, %d starts per model, the implicit scheme with $m=%d$
substep(s) per day, and growth threshold $\delta=%.3f$ in validation NSE.
""" % (js["args"]["starts"], SUB, js["args"]["delta"]))
L.append(r"""\subsection{Gradient check}
Table~\ref{tab:grad} compares the adjoint gradient with central finite differences on 12 random
parameters (always including the rain-share logit) of a network with four storages, eight fluxes and rain
split between $S_0$ and a parallel fast store (97 parameters, three years of daily forcing), and with the
forward-sensitivity gradient on all parameters. It also compares the compiled (C) loops with the pure-Python
reference implementation.
\begin{table}[h]\centering\small
\begin{tabular}{lcccc}\toprule
scheme, substeps & max rel.\ err.\ vs FD & median rel.\ err.\ vs FD & adjoint vs forward & C vs Python\\\midrule
""")
for g in gc:
    L.append(f"{g['scheme']}, {g.get('substeps', 1)} & {g['max_rel_err_adjoint_vs_fd']:.1e} & {g['median_rel_err_adjoint_vs_fd']:.1e} & {g['adjoint_vs_forward']:.1e} & {g.get('compiled_vs_python', float('nan')):.1e}\\\\\n")
L.append(r"""\bottomrule\end{tabular}
\caption{Analytic gradients versus finite differences ($h=10^{-6}$). The residual differences are
at the level of finite-difference truncation and round-off.}\label{tab:grad}\end{table}
""")
L.append(r"""\subsection{Growth and stopping}
\begin{table}[h]\centering\small
\begin{tabular}{llcccc}\toprule
step & model / candidate & train NSE & val NSE & test NSE & decision\\\midrule
""")
h0 = hist[0]
L.append(f"0 & M1: one storage & {f3(h0['metrics']['train']['nse'])} & {f3(h0['metrics']['val']['nse'])} & {f3(h0['metrics']['test']['nse'])} & start\\\\\n")
for h in hist[1:]:
    for c in sorted(h["candidates"], key=lambda c: -c["metrics"]["val"]["nse"]):
        dec = ("\\textbf{accept}" if h["accepted"] else "best, rejected (stop)") if c["tag"] == h["best_candidate"] else ""
        L.append(f"{h['step']} & {c['tag']} & {f3(c['metrics']['train']['nse'])} & {f3(c['metrics']['val']['nse'])} & {f3(c['metrics']['test']['nse'])} & {dec}\\\\\n")
    L.append("\\midrule\n")
L[-1] = ""
nc = js["noise_ceiling"]
L.append(r"""\bottomrule\end{tabular}
\caption{Growth path. NSE is against the noisy observations; the NSE of the \emph{true} discharge
against the same observations (the best any model can do) is %s (train), %s (validation) and %s (test).}
\label{tab:growth}\end{table}
""" % (f3(nc["train"]), f3(nc["val"]), f3(nc["test"])))
L.append(r"""\begin{figure}[h]\centering\includegraphics[width=0.75\linewidth]{figures/growth.pdf}
\caption{Validation NSE of every candidate at every growth step; the line joins accepted models.}
\label{fig:growth}\end{figure}
\begin{figure}[h]\centering\includegraphics[width=\linewidth]{figures/hydrograph.pdf}
\caption{First test year: rainfall, noisy observations, true discharge, the one-storage model and the selected model.}
\label{fig:hydro}\end{figure}
""")
L.append(r"""\subsection{Recovery of the flux laws and storages}
The selected structure is: \emph{%s}. Figure~\ref{fig:flux} overlays the learned and true flux laws.
The shaded band is the range of storage the true system visits (0.5--99.5 percentiles); outside it
the data say nothing about the curve. Relative RMSE of the learned law within that band, normalised by
the range of the true flux: %s. Because only changes of storage enter the water balance, a
storage that never empties is identifiable only up to a constant offset (a ``dead'' storage
below the range visited); the dotted curves show the learned law shifted by the difference
between the mean true and the mean simulated storage. The quantity that \emph{is} identifiable
is the flux time series. Its NSE against the true internal flux, with the mean annual
amount (learned vs true, mm\,yr$^{-1}$), is: %s. Figure~\ref{fig:storage} compares the simulated internal storages,
which were never observed, with the true ones: %s.
\begin{figure}[h]\centering\includegraphics[width=\linewidth]{figures/flux_recovery.pdf}
\caption{Learned (solid) and true (dashed) flux laws of the selected model. ET is shown per unit PET.}
\label{fig:flux}\end{figure}
\begin{figure}[h]\centering\includegraphics[width=\linewidth]{figures/storages.pdf}
\caption{Simulated internal storages of the selected model and the true storages.}
\label{fig:storage}\end{figure}
""" % (final["structure"].describe().replace("->", r"$\to$"),
       ", ".join(f"{_tex(k)}: {100*v:.1f}\\%" for k, v in flux_err.items()) or "n/a",
       "; ".join(f"{_tex(k)}: {v['nse']:.3f} ({365*v['mean_learned']:.0f} vs {365*v['mean_true']:.0f})" for k, v in flux_series.items()) or "n/a",
       "; ".join(f"$S_{k[1]}$: correlation {v['r']:.3f}, mean {v['mean_learned']:.0f} vs {v['mean_true']:.0f} mm" for k, v in storage_corr.items())))
L.append(r"""\subsection{Implicit versus explicit stepping}\label{sec:scheme}
\paragraph{Forward accuracy with the true laws.} Table~\ref{tab:scheme} runs the \emph{true} flux laws
with each scheme and step size and compares the daily discharge with a reference solution (480
implicit substeps per day). The flashy variant multiplies the quickflow coefficient by ten.
\begin{table}[h]\centering\small
\begin{tabular}{llccc}\toprule
case & scheme, $\Delta t$ & NSE vs reference & volume error (\%) & steps with $S<0$\\\midrule
""")
for case, rows in sd.items():
    cname = "synthetic basin" if case.startswith("synthetic") else "flashy ($10\\times$ quickflow)"
    for k, v in rows.items():
        if "status" in v:
            L.append(f"{cname} & {k} & diverged & -- & {v['negative_storage_steps']}\\\\\n")
        else:
            L.append(f"{cname} & {k} & {v['nse_vs_reference']:.3f} & {v['volume_error_pct']:+.2f} & {v['negative_storage_steps']}\\\\\n")
    L.append("\\midrule\n")
L[-1] = ""
cmpj = js["scheme_comparison"]
for sch in ("implicit", "explicit"):
    cmpj[sch]["metrics"] = evaluate(final["structure"], Config(scheme=sch, substeps=SUB), data, res["cmp"][sch]["theta"])[0]
L.append(r"""\bottomrule\end{tabular}\caption{Forward discretisation error of the two schemes with the true flux laws.}
\label{tab:scheme}\end{table}
\paragraph{Learning with each scheme.} Fitting the selected structure from cold starts with each scheme
(same substeps) gives test NSE %s (implicit) and %s (explicit), validation NSE %s and %s, and minimum
simulated storage %.2f and %.2f\,mm. Because the flux laws are learned, each scheme learns
\emph{effective} laws for its own step: discretisation error is partly absorbed into the curves, which is
another reason to prefer the scheme with the smaller error at the step used.
""" % (f3(cmpj["implicit"]["metrics"]["test"]["nse"]), f3(cmpj["explicit"]["metrics"]["test"]["nse"]),
       f3(cmpj["implicit"]["metrics"]["val"]["nse"]), f3(cmpj["explicit"]["metrics"]["val"]["nse"]),
       cmpj["implicit"]["metrics"]["min_storage"], cmpj["explicit"]["metrics"]["min_storage"]))
runs = [r for r in ("synthetic", "synthetic_sub4") if os.path.exists(os.path.join(R, r, "recovery.json")) or r == RUN]
if len(runs) > 1:
    L.append(r"""\subsection{Effect of the model time step}
Table~\ref{tab:dt} repeats the whole procedure with one step per day and with four substeps per day.
\begin{table}[h]\centering\small
\begin{tabular}{lccccc}\toprule
model step & selected structure & val NSE & test NSE & flux-series NSE (ET, quick, perc., base) & runtime (min)\\\midrule
""")
    for r in runs:
        jr = json.load(open(os.path.join(R, r, "results.json")))
        rec = dict(flux_series=flux_series) if r == RUN else json.load(open(os.path.join(R, r, "recovery.json")))
        sub = jr["args"].get("substeps", 1)
        nres = jr["final"].split(":")[0]
        fs = ", ".join(f"{v['nse']:.2f}" for v in rec["flux_series"].values())
        L.append(f"{'1 day' if sub == 1 else f'{24 // sub} h'} & {nres} ({jr['final'].split(':')[1].split('reservoir')[0].strip()} storages) & "
                 f"{jr['final_metrics']['val']['nse']:.3f} & {jr['final_metrics']['test']['nse']:.3f} & {fs} & {jr['runtime_s'] / 60:.0f}\\\\\n")
    L.append(r"""\bottomrule\end{tabular}
\caption{Growth results for two model time steps (implicit scheme). The noise ceiling is %s (validation) and %s (test).}
\label{tab:dt}\end{table}
At one step per day the backward-Euler discretisation error of the quickflow store limits skill
(Table~\ref{tab:scheme}); the learned laws partly absorb it, which distorts them. With substeps the
selected model approaches the noise ceiling and the learned laws move closer to the true ones.
""" % (f3(nc["val"]), f3(nc["test"])))
open(os.path.join(LX, "results_section.tex"), "w").write("".join(L))
json.dump(dict(flux_rel_rmse=flux_err, flux_series=flux_series, storage=storage_corr), open(os.path.join(R, RUN, "recovery.json"), "w"), indent=1)
print(json.dumps(dict(flux_rel_rmse=flux_err, flux_series=flux_series, storage=storage_corr), indent=1))
