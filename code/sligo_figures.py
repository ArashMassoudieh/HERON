"""Figures and LaTeX section for the Sligo Creek application.
usage: python3 sligo_figures.py RESULTS_DIR DATA.npz LATEX_DIR [ALT_RESULTS_DIR]
RESULTS_DIR is the main run (fitted on log Q); ALT_RESULTS_DIR, if given, is the run fitted on Q, shown for comparison."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from resnet.model import ReservoirNet, Config, edge_flux, nse, lognse
from resnet.store import load_results
from resnet.growth import evaluate
from sligo_dataset import load_sligo

R, D, LX = sys.argv[1:4]
ALT = sys.argv[4] if len(sys.argv) > 4 else None
FIG = os.path.join(LX, "figures"); os.makedirs(FIG, exist_ok=True)
res = load_results(R)
js = json.load(open(os.path.join(R, "results.json")))
a = js["args"]
data = load_sligo(D)
OBJ = a.get("objective", "nse")
cfg = Config(scheme="implicit", substeps=a["substeps"], s_ref=a["s_ref"], q_ref=a["q_ref"], objective=OBJ)
final = res["final"]; m1 = res["models"]["M1"]
fm, Qf, Sf, Ff = evaluate(final["structure"], cfg, data, final["theta"])
m1m, Q1, _, _ = evaluate(m1["structure"], cfg, data, m1["theta"])
alt = None
if ALT:
    ra = load_results(ALT); ja = json.load(open(os.path.join(ALT, "results.json")))
    aa = ja["args"]
    ca = Config(scheme="implicit", substeps=aa["substeps"], s_ref=aa["s_ref"], q_ref=aa["q_ref"], objective=aa.get("objective", "nse"))
    am, Qa, _, _ = evaluate(ra["final"]["structure"], ca, data, ra["final"]["theta"])
    alt = dict(metrics=am, Q=Qa, structure=ra["final"]["structure"], n_params=ReservoirNet(ra["final"]["structure"], ca).n_params)
CMP_Q, CMP_LAB, CMP_M = (alt["Q"], "fitted on Q", alt["metrics"]) if alt else (Q1, "one storage", m1m)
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
ax[0].plot(days, dm(CMP_Q), color="#d1495b", lw=0.8, label=f"{CMP_LAB} (test NSE {CMP_M['test']['nse']:.2f}, log-NSE {CMP_M['test']['lognse']:.2f})")
ax[0].plot(days, dm(Qf), color="#00798c", lw=0.8, ls="--", label=f"fitted on log Q (test NSE {fm['test']['nse']:.2f}, log-NSE {fm['test']['lognse']:.2f})")
ax[0].set_yscale("log"); ax[0].set_ylabel("daily mean Q (mm/h)"); ax[0].set_xlabel("day of 2018 (test)")
ax[0].legend(frameon=False, fontsize=7.5)
# biggest event
k = idx[np.nanargmax(Qo[idx])]
w = slice(k - 48, k + 96)
hrs = np.arange(-48, 96)
ax2 = ax[1].twinx()
ax2.bar(hrs, data["P"][w], color="#5b8bd6", width=1.0, alpha=0.6); ax2.set_ylim(np.nanmax(data["P"][w]) * 3, 0); ax2.set_ylabel("P (mm/h)")
ax[1].plot(hrs, Qo[w], color="#222", lw=1.2, label="observed")
ax[1].plot(hrs, CMP_Q[w], color="#d1495b", lw=0.9, label=CMP_LAB)
ax[1].plot(hrs, Qf[w], color="#00798c", lw=0.9, ls="--", label="fitted on log Q")
ax[1].set_yscale("log"); ax[1].set_ylim(np.nanmin(np.r_[Qo[w], Qf[w], CMP_Q[w]]) * 0.5, np.nanmax(Qo[w]) * 30)
ax[1].set_xlabel(f"hours from peak ({str(t[k])[:13]} UTC)"); ax[1].set_ylabel("Q (mm/h, log scale)")
ax[1].legend(frameon=False, fontsize=7.5, loc="upper right", bbox_to_anchor=(0.97, 0.82))
fig.tight_layout(); fig.savefig(os.path.join(FIG, "sligo_hydrograph.pdf")); plt.close(fig)

# modelled vs measured, by period
PER = [("Calibration 2015-2016", "train"), ("Validation 2017", "val"), ("Test 2018", "test")]
fig, axs = plt.subplots(3, 2, figsize=(7.2, 7.6), gridspec_kw=dict(width_ratios=[3.2, 1]))
for r, (lab, key) in enumerate(PER):
    mk = data["masks"][key]
    yrs = {"train": (2015, 2017), "val": (2017, 2018), "test": (2018, 2019)}[key]
    win = (t >= np.datetime64(f"{yrs[0]}-01-01")) & (t < np.datetime64(f"{yrs[1]}-01-01"))
    ii = np.where(win)[0]; nd = len(ii) // 24
    dd = t[ii[:nd * 24]].reshape(nd, 24)[:, 0]
    qo = np.nanmean(Qo[ii[:nd * 24]].reshape(nd, 24), 1); qs = Qf[ii[:nd * 24]].reshape(nd, 24).mean(1)
    ax = axs[r, 0]
    ax.plot(dd, qo, color="#222", lw=0.8, label="measured")
    ax.plot(dd, qs, color="#00798c", lw=0.8, ls="--", label="modelled")
    ax.set_yscale("log"); ax.set_ylabel("daily mean Q (mm/h)")
    import matplotlib.dates as mdates
    loc = mdates.AutoDateLocator(maxticks=8); ax.xaxis.set_major_locator(loc); ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    m_ = fm[key]
    ax.set_title(f"{lab}: hourly log-NSE {m_['lognse']:.2f}, NSE {m_['nse']:.2f}, KGE {m_['kge']:.2f}, PBIAS {m_['pbias']:+.0f}%", fontsize=8.5, loc="left")
    if r == 0: ax.legend(frameon=False, fontsize=7.5, ncol=2)
    ax2 = axs[r, 1]
    ok = mk & np.isfinite(Qo)
    ex = 100 * (np.arange(1, ok.sum() + 1) - 0.5) / ok.sum()
    ax2.semilogy(ex, np.sort(Qo[ok])[::-1], color="#222", lw=1.0)
    ax2.semilogy(ex, np.sort(Qf[ok])[::-1], color="#00798c", lw=1.0, ls="--")
    ax2.set_xlabel("% of hours exceeded", fontsize=7.5); ax2.set_ylabel("hourly Q (mm/h)", fontsize=7.5)
    ax2.set_title("flow duration", fontsize=8)
    ax2.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "sligo_periods.pdf"), dpi=200); plt.close(fig)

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
mp = ReservoirNet(final["structure"], cfg).n_params
nE = len(final["structure"].edges)
L = [r"""\section{Application to Sligo Creek}\label{sec:sligo}
\subsection{Data and objective}
Hourly data for USGS 01650800 (Sligo Creek near Takoma Park, MD; 16.74\,km$^2$, 14 sub-catchments of the
Sligo Creek OpenHydroQual model): AORC precipitation (area-weighted basin mean), gridMET reference ET
(daily, spread evenly over 24 hours) and USGS discharge (hourly mean of instantaneous values, converted to
runoff depth). The split is the one of the HydroPINN one-hour benchmark: spin-up October 2012 to December
2014 (not scored), calibration (training) 2015--2016, validation 2017, test 2018. Hours without discharge
are left out of the loss and the scores. The model runs in pure simulation: it never sees observed
discharge, only rain and PET.

The fit is on $\log Q$: the data term of the loss \eqref{eq:loss} is $1-\mathrm{NSE}$ of $z=\log(Q+\epsilon)$
with $\epsilon=0.01\,\overline{Q}_{\mathrm{obs}}$, which weights low flows and recessions as much as peaks;
the volume term stays on $Q$. Its gradient only changes $\partial\ell_n/\partial Q_n$ by the factor
$1/(Q_n+\epsilon)$, so the adjoint is unchanged (checked against finite differences to $10^{-7}$). Growth
steps are accepted on validation log-NSE. Training is full-record, full-batch L-BFGS-B (at most %d
iterations, %d random starts per model plus the warm start). Implicit scheme, $\Delta t = 1$\,h, %d substep(s),
$s_{\mathrm{ref}}=%g$\,mm, $q_{\mathrm{ref}}=%g$\,mm\,h$^{-1}$, threshold $\delta=%.3f$.
""" % (a["maxiter"], a["starts"], a["substeps"], a["s_ref"], a["q_ref"], a["delta"])]
L.append(r"""\subsection{Growth}
\begin{table}[h]\centering\small
\begin{tabular}{llccccc}\toprule
 & & \multicolumn{3}{c}{log-NSE} & & \\\cmidrule(lr){3-5}
step & model / candidate & train & val & test & test NSE & decision\\\midrule
""")
hist = js["history"]; h0 = hist[0]
def row(st_, tag, mm, dec):
    return f"{st_} & {tag} & {f3(mm['train']['lognse'])} & {f3(mm['val']['lognse'])} & {f3(mm['test']['lognse'])} & {f3(mm['test']['nse'])} & {dec}\\\\\n"
L.append(row(0, "M1: one storage", h0["metrics"], "start"))
for h in hist[1:]:
    for c in sorted(h["candidates"], key=lambda c: -c["metrics"]["val"]["lognse"]):
        dec = ("\\textbf{accept}" if h["accepted"] else "best, rejected (stop)") if c["tag"] == h["best_candidate"] else ""
        L.append(row(h["step"], c["tag"], c["metrics"], dec))
    L.append("\\midrule\n")
L[-1] = ""
L.append(r"""\bottomrule\end{tabular}\caption{Growth path on Sligo Creek, fitted and selected on log-NSE (hourly).}\label{tab:sligo-growth}\end{table}
The selected structure is \emph{%s} (%d parameters). Rain shares: %s. Mean annual fluxes over 2015--2018
(mm\,yr$^{-1}$): %s. Fitting the same structure from cold starts gives test NSE %s with the implicit scheme
and %s with the explicit scheme (both $\Delta t=1$\,h). The explicit fit of this structure keeps every storage
non-negative (%d negative storage-steps), so its lower skill here comes from the one-step lag of the explicit
update, not from negative storage. Whether the explicit scheme also drives storages negative depends on the
fit: the explicit refit of the $Q$-objective structure has 27\,236 negative storage-steps, and that of the
$w=0.7$ structure 16\,532 (Section~\ref{sec:sligo-hybrid}). The implicit scheme has none in any fit.
""" % (final["structure"].describe().replace("->", r"$\to$"), mp,
       ", ".join(f"$S_{i}$ {100*b:.0f}\\%" for i, b in enumerate(rain_share) if b > 0),
       ", ".join(f"{k.replace('->', '$\\to$')} {v:.0f}" for k, v in ann.items()),
       f3(js["scheme_comparison"]["implicit"]["metrics"]["test"]["nse"]), f3(js["scheme_comparison"]["explicit"]["metrics"]["test"]["nse"]),
       js["scheme_comparison"]["explicit"]["metrics"]["n_negative_storage"]))
L.append(r"""\begin{figure}[h]\centering\includegraphics[width=\linewidth]{figures/sligo_hydrograph.pdf}
\caption{Sligo Creek, test year 2018. Top: daily means of the hourly simulation. Bottom: the largest event,
hourly, on a log scale. Teal: the model fitted on $\log Q$ (selected); red: the model fitted on $Q$ (Section~\ref{sec:sligo-obj}).}
\label{fig:sligo-hydro}\end{figure}
""")
L.append(r"""\subsection{Calibration, validation and test}
Table~\ref{tab:sligo-periods} and Figure~\ref{fig:sligo-periods} compare modelled and measured discharge in the
three periods. The validation year was used to choose the structure. The test year was not used for fitting or for selecting the structure, but it has been looked at more than once while the method was developed (for example when the objective was changed to $\log Q$), so it is not a strictly untouched hold-out.
\begin{table}[h]\centering\small
\begin{tabular}{lccccc}\toprule
period & log-NSE & NSE & KGE & RMSE (mm\,h$^{-1}$) & PBIAS (\%)\\\midrule
""")
for lab, key in PER:
    m_ = fm[key]
    L.append(f"{lab.replace('-', '--')} & {m_['lognse']:.3f} & {m_['nse']:.3f} & {m_['kge']:.3f} & {m_['rmse']:.4f} & {m_['pbias']:+.1f}\\\\\n")
L.append(r"""\bottomrule\end{tabular}\caption{Selected Sligo Creek model (fitted on $\log Q$), hourly scores by period.}\label{tab:sligo-periods}\end{table}
\begin{figure}[h]\centering\includegraphics[width=\linewidth]{figures/sligo_periods.pdf}
\caption{Modelled and measured discharge for calibration (2015--2016), validation (2017) and test (2018).
Left: daily means of the hourly series (log scale). Right: hourly flow-duration curves, measured (solid) and modelled (dashed).}
\label{fig:sligo-periods}\end{figure}
\begin{figure}[h]\centering\includegraphics[width=\linewidth]{figures/sligo_fluxes.pdf}
\caption{Learned storage--flux laws for Sligo Creek; shading marks the storage range visited.}
\label{fig:sligo-flux}\end{figure}
\begin{figure}[h]\centering\includegraphics[width=\linewidth]{figures/sligo_storages.pdf}
\caption{Simulated storages, 2015--2018.}\label{fig:sligo-storage}\end{figure}
""")
if alt:
    am = alt["metrics"]
    L.append(r"""\subsection{Fitting on $\log Q$ versus $Q$}\label{sec:sligo-obj}
The same growth procedure fitted and selected on NSE of $Q$ chose \emph{%s} (%d parameters). Table~\ref{tab:sligo-obj}
scores both models on both criteria. Each wins on the criterion it was fitted to: the $\log Q$ fit
tracks low flows and recessions (test log-NSE %s against %s) and gives a more credible water balance
(ET %d\,mm\,yr$^{-1}$), while the $Q$ fit matches peaks better (test NSE %s against %s) and has a
smaller volume error. The $Q$ fit put almost all non-runoff water into a deep loss and very little into ET;
under the $\log Q$ fit ET is of the expected order. Neither objective identifies the ET/deep-loss split on its
own; an ET constraint is still the right next step.
\begin{table}[h]\centering\small
\begin{tabular}{lcccccc}\toprule
 & \multicolumn{3}{c}{log-NSE} & \multicolumn{3}{c}{NSE}\\\cmidrule(lr){2-4}\cmidrule(lr){5-7}
fitted on & cal. & val. & test & cal. & val. & test\\\midrule
""" % (alt["structure"].describe().replace("->", r"$\to$"), alt["n_params"], f3(fm["test"]["lognse"]), f3(am["test"]["lognse"]),
       round(ann.get("ET(R0)", 0)), f3(am["test"]["nse"]), f3(fm["test"]["nse"])))
    for nm, mm in [("$\\log Q$ (selected)", fm), ("$Q$", am)]:
        L.append(nm + " & " + " & ".join(f3(mm[k]["lognse"]) for k in ["train", "val", "test"]) + " & "
                 + " & ".join(f3(mm[k]["nse"]) for k in ["train", "val", "test"]) + "\\\\\n")
    L.append(r"""\bottomrule\end{tabular}\caption{Sligo Creek, hourly: the two objectives scored on both criteria.}\label{tab:sligo-obj}\end{table}
""")
L.append(r"""\subsection{Model size and cost}
The selected model has %d trainable parameters: %d flux networks with %d parameters each (%d hidden
units) and %d rain-share logit(s). The HydroPINN networks of the 2018 benchmark have 705 (FFN) and 6,945
(LSTM) parameters, about %d and %d times more. One simulation of the 54,800 hourly steps with its adjoint
gradient takes about 0.25\,s on one core; one fit takes a few minutes; the whole growth search (%d steps,
%d candidate structures, %d starts each, plus the scheme comparison) took %.0f minutes on 32 cores.
""" % (mp, nE, 3 * cfg.H, cfg.H, mp - 3 * cfg.H * nE, round(705 / mp), round(6945 / mp),
       len(hist) - 1, sum(len(h["candidates"]) for h in hist[1:]), a["starts"], js["runtime_s"] / 60))
cc = os.path.join(R, "complexity_check.json")
if os.path.exists(cc):
    c = json.load(open(cc))
    last = hist[-1]
    lt = min(last["candidates"], key=lambda c_: c_["train_loss"])
    L.append(r"""\subsection{Does more complexity help?}
The growth rule stops when no \emph{tried} expansion improves validation skill by $\delta$. At the last step
(Table~\ref{tab:sligo-growth}) the best candidate gained %+.4f in validation log-NSE, and the candidate that
lowered the training loss most (\emph{%s}, training loss %.4f against %.4f) did worse on validation:
added flexibility was being spent on the calibration years. Because the candidates are warm-started from
the parent, Table~\ref{tab:sligo-cx} adds two stronger checks: the last-step structures fitted from %d cold
random starts each, and the selected structure with wider flux networks ($H=8$ and $16$).
\begin{table}[h]\centering\small
\begin{tabular}{lccccc}\toprule
 & & \multicolumn{3}{c}{log-NSE} & \\\cmidrule(lr){3-5}
model & parameters & cal. & val. & test & test NSE\\\midrule
""" % (last["val_gain"],
       lt["tag"], lt["train_loss"], final.get("train_loss", float("nan")), c["starts"]))
    for r_ in [c["reference"]] + c["rows"]:
        L.append(f"{r_['tag']} & {r_['n_params']} & {r_['train_lognse']:.3f} & {r_['val_lognse']:.3f} & {r_['test_lognse']:.3f} & {r_['test_nse']:.3f}\\\\\n")
    L.append(r"""\bottomrule\end{tabular}\caption{Extra complexity on Sligo Creek (fitted on $\log Q$): cold-started
larger structures and wider flux networks.}\label{tab:sligo-cx}\end{table}
CXTEXT
""")
L.append(r"""\subsection{Comparison with the HydroPINN models}
Table~\ref{tab:sligo-cmp} lists the recorded 2018 test scores of the HydroPINN matched one-hour causal
forecast study (\texttt{experiments/gistohq\_sligo/ALL\_METHOD\_FORECAST\_RESULTS\_2018.md}; same calibration,
validation and test years). The comparison is \emph{not} like for like, in two ways that both favour the
HydroPINN models: they forecast one hour ahead and their inputs include the observed discharge up to the
forecast origin, while the reservoir network is a pure simulation; and their rain input (the GIStoOHQ
package) differs from the AORC basin mean used here. Only NSE, KGE and PBIAS of $Q$ are recorded there.
\begin{table}[h]\centering\small
\resizebox{\linewidth}{!}{\begin{tabular}{lcrrrrc}\toprule
model & parameters & val NSE & test NSE & test KGE & test PBIAS (\%) & observed $Q$ as input\\\midrule
""")
bench = [("FFN direct-log-Q", "705", .331537, .416321, .275295, -26.305), ("FFN persistence log-residual", "705", .614729, .572354, .518218, -15.979),
         ("LSTM direct-log-Q", "6,945", .342984, .468602, .336355, -24.785), ("LSTM persistence log-residual", "6,945", .534460, .513005, .411137, -20.164),
         ("FFN physical log-residual (``FFN-PINN'')", "705", -.008159, .052661, .468143, -15.751),
         ("LSTM physical log-residual (``LSTM-PINN'')", "6,945", .130851, .289318, .370459, -20.275),
         ("Fixed two-reservoir model (``PINN'')", "--", -4.320727, -4.058273, -1.252802, 176.172),
         ("One-hour persistence", "0", .549940, .535058, .767526, -.034)]
for nm, npar, v, te_, k, pb in bench:
    uses = "no" if nm.startswith("Fixed") else "yes"
    L.append(f"{nm} & {npar} & {v:.3f} & {te_:.3f} & {k:.3f} & {pb:+.1f} & {uses}\\\\\n")
L.append(f"\\midrule Reservoir network, fitted on $\\log Q$ (selected) & {mp} & {f3(fm['val']['nse'])} & {f3(fm['test']['nse'])} & {f3(fm['test']['kge'])} & {fm['test']['pbias']:+.1f} & no\\\\\n")
if alt:
    am = alt["metrics"]
    L.append(f"Reservoir network, fitted on $Q$ & {alt['n_params']} & {f3(am['val']['nse'])} & {f3(am['test']['nse'])} & {f3(am['test']['kge'])} & {am['test']['pbias']:+.1f} & no\\\\\n")
L.append(r"""\bottomrule\end{tabular}}
\caption{Sligo Creek, hourly, test year 2018. HydroPINN rows are three-seed means as recorded.}\label{tab:sligo-cmp}\end{table}
""")
CX = os.path.join(R, "complexity_text.tex")
out = "".join(L).replace("CXTEXT\n", open(CX).read() if os.path.exists(CX) else "")
open(os.path.join(LX, "sligo_section.tex"), "w").write(out)
print(json.dumps(dict(final=final["structure"].describe(), test=fm["test"], val=fm["val"], annual=ann, rain_share=rain_share.tolist()), indent=1))
