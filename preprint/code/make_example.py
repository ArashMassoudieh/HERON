"""Figures and LaTeX text of the synthetic example (Section 7 of the preprint).

usage (from this folder): python3 make_example.py ../results ..
Reads results/synthetic_example.json, results/gradcheck.json and results/scheme_example.json;
writes figures/*.pdf and example_text.tex.
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PROP = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(PROP, "code"))
from resnet.model import Structure, Edge, Config, OUT, INT, ET, edge_flux  # noqa: E402
from resnet.synthetic import make_dataset, true_laws  # noqa: E402
from resnet.growth import evaluate  # noqa: E402

R, OUTDIR = sys.argv[1], sys.argv[2]
FIG = os.path.join(OUTDIR, "figures"); os.makedirs(FIG, exist_ok=True)
ex = json.load(open(os.path.join(R, "synthetic_example.json")))
gc = json.load(open(os.path.join(R, "gradcheck.json")))
sd = json.load(open(os.path.join(R, "scheme_example.json")))
RISE = 0.5
TRUE_LAWS = true_laws(RISE)
data = make_dataset(rise=RISE)
ST = Structure(2, (Edge(0, ET), Edge(0, OUT), Edge(0, INT, 1), Edge(1, OUT), Edge(1, INT, 0)))
SUB = ex["args"]["substeps"]
W = sorted(ex["fits"], key=float)
COL = {"0.0": "#257de0", "0.5": "#f47230", "1.0": "#00b894"}
LAB = {w: rf"$\rho={float(w):g}$" for w in W}
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "xtick.color": "#444444", "ytick.color": "#444444",
                     "lines.linewidth": 1.2})

sims = {}
for w in W:
    f = ex["fits"][w]
    cfg = Config(scheme="implicit", substeps=SUB, objective="hybrid", log_weight=float(w))
    _, Q, S, F = evaluate(ST, cfg, data, np.array(f["theta"]))
    sims[w] = (Q, S, F, cfg)

# ---- Figure: hydrograph, first test year, log scale
a, b = 11 * 365, 12 * 365
d = np.arange(b - a)
fig, ax = plt.subplots(2, 1, figsize=(7.0, 4.2), sharex=True, gridspec_kw=dict(height_ratios=[1, 3]))
ax[0].bar(d, data["P"][a:b], color="#8a8a8a", width=1.0)
ax[0].invert_yaxis(); ax[0].set_ylabel("P (mm d$^{-1}$)")
ax[1].plot(d, data["Qobs"][a:b], ".", ms=2.2, color="#9a9a9a", label="observed (truth + 10% noise)", zorder=1)
ax[1].plot(d, data["Q"][a:b], color="#191919", lw=1.6, label="true discharge", zorder=2)
for w in W:
    ax[1].plot(d, sims[w][0][a:b], color=COL[w], lw=1.0, label="fit, " + LAB[w], zorder=3)
ax[1].set_yscale("log"); ax[1].set_ylabel("Q (mm d$^{-1}$)"); ax[1].set_xlabel("day of first test year")
ax[1].legend(frameon=False, fontsize=7.5, loc="upper right", ncol=2)
ax[1].grid(axis="y", color="#e6e6e6", lw=0.6)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "hydrograph.pdf")); plt.close(fig)

# ---- Figure: learned vs true laws (learned shifted by the storage offset), over the visited range
fig, axs = plt.subplots(1, 5, figsize=(7.2, 2.1))
names = {"ET(R0)": r"ET per unit PET, $S_0$", "R0->outlet": r"quickflow, $S_0$",
         "R0->R1": r"percolation, $S_0$", "R1->outlet": r"baseflow, $S_1$", "R1->R0": r"capillary rise, $S_1$"}
for j, e in enumerate(ST.edges):
    lab = e.label(); axj = axs[j]
    lo, hi = np.percentile(data["S"][1:, e.src], [0.5, 99.5])
    s = np.linspace(0.0, hi * 1.1, 300)
    ft = TRUE_LAWS[lab](s, 1.0) if e.kind == ET else TRUE_LAWS[lab](s)
    axj.axvspan(lo, hi, color="#f0f0f0", lw=0)
    for w in W:
        f = ex["fits"][w]; off = f["storages"][f"S{e.src}"]["mean_learned"] - f["storages"][f"S{e.src}"]["mean_true"]
        th = np.array(f["theta"]).reshape(len(ST.edges), -1)[j]
        sl = s + off
        ok = sl >= 0
        fl = edge_flux(th, e.kind, np.maximum(sl, 0), np.ones_like(s), sims[w][3])[0]
        axj.plot(s[ok], fl[ok], color=COL[w], lw=1.1, label=LAB[w])
    axj.plot(s, ft, color="#191919", lw=1.4, ls="--", label="true")
    axj.set_title(names[lab], fontsize=7.5); axj.set_xlabel("true storage (mm)", fontsize=7.5)
    if e.kind != ET:
        axj.set_ylim(0, ft[s <= hi].max() * 1.3)
axs[0].set_ylabel("flux (mm d$^{-1}$)")
axs[0].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "flux_laws.pdf")); plt.close(fig)

# ---- LaTeX
def f3(x): return f"{x:.3f}"
def sci(x):
    m, e_ = f"{x:.1e}".split("e"); return rf"${m}\times10^{{{int(e_)}}}$"

c = ex["ceiling"]
lines = []
L = lines.append
L(r"""\subsection{Set-up}
The true catchment has the structure of \cref{fig:net}: a soil store $S_0$ with
$\mathrm{ET}=\mathrm{PET}\,(1-e^{-S_0/30})$, quickflow $50\,(S_0/200)^3$ and percolation $0.02\,S_0$, and a
groundwater store $S_1$ with baseflow $0.5\,(S_1/100)^{1.5}$ and capillary rise back to the soil
$0.5\tanh(S_1/150)$ (mm and mm\,d$^{-1}$). The exchange between the two stores therefore runs both ways: its net value,
percolation minus capillary rise, is downward when the soil is wet and upward when it is dry. Fourteen years of daily
rainfall (stochastic occurrence and gamma-distributed depths, about 1140\,mm\,yr$^{-1}$) and seasonal PET (about
950\,mm\,yr$^{-1}$) drive the truth, which is integrated with 48 implicit substeps per day (each solved to round-off by the sweeps of
\cref{prop:gs}) so that it is effectively the continuous solution. Daily mean discharge is corrupted with 10\% multiplicative log-normal noise.
Year~1 is spin-up (repeated twice more before the record), years 2--8 are used for training, 9--11 for
validation and 12--14 for testing. Only outlet discharge is used for fitting; the internal fluxes and storages
are kept for evaluation.

The model has the true structure (the structure is given, not searched for) and five learned laws with $H=4$ units
each (60 weights), $s_{\mathrm{ref}}=100$\,mm, $q_{\mathrm{ref}}=1$\,mm\,d$^{-1}$, """ + f"$m={SUB}$" + r""" substeps per day,
$w_V=0.1$ and $\gamma=10^{-6}$. Weights are fitted by L-BFGS-B \citep{Byrd1995} with the adjoint gradient,
from """ + str(ex["args"]["starts"]) + r""" random starts per objective; the start with the lowest \emph{training} loss is kept, so validation
data play no part in the fit. We fit with $\rho=0$ (discharge only), $\rho=0.5$ and $\rho=1$ (log-discharge only).
""")

L(r"""\subsection{Gradient verification}
\Cref{tab:grad} checks the adjoint gradient \eqref{eq:grad} on a larger network than the example: four storages and ten edges
(three stores in series with two-way exchange between neighbors and a deep loss from the last, plus a parallel fast
store taking a learned share of rain; 121 parameters) on three years of daily forcing at random weights. The adjoint is
compared with the forward-sensitivity gradient on all parameters and with central finite differences, step
$10^{-6}\max(1,|\theta_k|)$, on 18 parameters that always include the rain logit and a weight of each return flow.
\begin{table}[h]\centering\small
\begin{tabular}{ccccc}\toprule
substeps $m$ & $\rho$ & adjoint vs FD, max rel. & adjoint vs FD, median rel. & adjoint vs forward\\\midrule
""")
for r in gc:
    L(f"{r['substeps']} & {r['rho']:g} & {sci(r['max_rel_fd'])} & {sci(r['median_rel_fd'])} & {sci(r['adj_vs_fwd'])}\\\\\n")
L(r"""\bottomrule\end{tabular}
\caption{Adjoint gradient against central finite differences (FD) and against forward sensitivities. The last
column is $\max_k|g^{\mathrm{adj}}_k-g^{\mathrm{fwd}}_k|/\max_k|g^{\mathrm{adj}}_k|$ over all 121 parameters.}
\label{tab:grad}\end{table}
The adjoint and forward-sensitivity gradients agree to round-off, as they must (\cref{cor:equal}); the agreement with
finite differences is at the level of the truncation and round-off error of the difference quotient.
""")

L(r"""\subsection{Discretization error of the implicit step}
\Cref{tab:scheme} runs the \emph{true} laws with the implicit scheme at three step sizes and compares the daily
discharge with a reference solution (480 implicit substeps per day). A ``flashy'' variant multiplies the quickflow
coefficient by ten. No step produces a negative storage, as guaranteed (\cref{prop:wellposed}); the error at a daily step
is the first-order error of backward Euler, and it is removed by substeps.
\begin{table}[h]\centering\small
\begin{tabular}{llcc}\toprule
case & step $\Delta t$ & NSE vs reference & volume error (\%)\\\midrule
""")
for case, short in [("synthetic catchment", "synthetic catchment"),
                    ("flashy", r"flashy ($10\times$ quickflow)")]:
    for lab in ["1 day", "6 h", "1 h"]:
        r = sd[case][lab]
        L(f"{short} & {lab} & {f3(r['nse_vs_reference'])} & {r['volume_error_pct']:.2f}\\\\\n")
    if "flashy" not in case:
        L(r"\midrule" + "\n")
L(r"""\bottomrule\end{tabular}\caption{Forward error of the implicit scheme with the true laws.}\label{tab:scheme}\end{table}
""")

L(r"""\subsection{Fit and recovery}
\Cref{tab:fit} reports skill on the noisy observations. Because of the noise, no model can reach NSE~1; the
true discharge itself scores """ + f"{f3(c['val']['nse'])} (validation) and {f3(c['test']['nse'])} (test) in NSE, and "
  + f"{f3(c['val']['lognse'])} and {f3(c['test']['lognse'])} in log-NSE" + r""". These are the ceilings.
\begin{table}[h]\centering\small
\begin{tabular}{lcccccc}\toprule
& \multicolumn{2}{c}{train} & \multicolumn{2}{c}{validation} & \multicolumn{2}{c}{test}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
objective & NSE & log-NSE & NSE & log-NSE & NSE & log-NSE\\\midrule
""")
for w in W:
    m = ex["fits"][w]["metrics"]
    L(LAB[w] + "".join(f" & {f3(m[p]['nse'])} & {f3(m[p]['lognse'])}" for p in ["train", "val", "test"]) + "\\\\\n")
L(r"\midrule true discharge (reference)" + "".join(f" & {f3(c[p]['nse'])} & {f3(c[p]['lognse'])}" for p in ["train", "val", "test"]) + "\\\\\n")
L(r"""\bottomrule\end{tabular}
\caption{Skill of the fitted model against the noisy observations, for three weights $\rho$ of the log-discharge term.}
\label{tab:fit}\end{table}
All three weights come within a few thousandths of the ceiling in both measures, so in this synthetic case, whose
noise is multiplicative and homogeneous, the choice of $\rho$ hardly matters for skill; its effect on real records,
where errors are not of one kind, is left to the application paper. The weight does change how well the internal
fluxes are recovered (below).

\begin{figure}[t]\centering\includegraphics[width=\linewidth]{figures/hydrograph.pdf}
\caption{First test year: rainfall, noisy observations, true discharge and the three fits (log scale).}
\label{fig:hydro}\end{figure}

\Cref{tab:recovery} compares the \emph{internal} fluxes, which were never observed, with the truth over the whole
record after spin-up, and the simulated storages with the true storages.
\begin{table}[h]\centering\small
\begin{tabular}{lccc}\toprule
""")
L(" & " + " & ".join(LAB[w] for w in W) + r"\\\midrule" + "\n")
L(r"\multicolumn{4}{l}{\emph{NSE of the daily flux series against the true internal flux (learned / true mean, mm\,yr$^{-1}$)}}\\" + "\n")
pretty = {"ET(R0)": "evapotranspiration", "R0->outlet": "quickflow", "R0->R1": "percolation", "R1->outlet": "baseflow",
          "R1->R0": "capillary rise", "net exchange": "net exchange (percolation $-$ rise)"}
for k in ["ET(R0)", "R0->outlet", "R0->R1", "R1->outlet", "R1->R0", "net exchange"]:
    L(pretty[k] + "".join(
        f" & {f3(ex['fits'][w]['flux_series'][k]['nse'])} ({ex['fits'][w]['flux_series'][k]['mean_learned']:.0f} / {ex['fits'][w]['flux_series'][k]['mean_true']:.0f})"
        for w in W) + "\\\\\n")
L(r"\multicolumn{4}{l}{\emph{Storages: correlation with the truth (learned / true mean, mm)}}\\" + "\n")
for k, nm in [("S0", "$S_0$ (soil)"), ("S1", "$S_1$ (groundwater)")]:
    L(nm + "".join(
        f" & {f3(ex['fits'][w]['storages'][k]['r'])} ({ex['fits'][w]['storages'][k]['mean_learned']:.0f} / {ex['fits'][w]['storages'][k]['mean_true']:.0f})"
        for w in W) + "\\\\\n")
L(r"""\bottomrule\end{tabular}
\caption{Recovery of unobserved internal fluxes and storages from outlet discharge alone.}
\label{tab:recovery}\end{table}

\begin{figure}[t]\centering\includegraphics[width=\linewidth]{figures/flux_laws.pdf}
\caption{Learned laws (solid) and true laws (dashed). Each learned law is plotted against true storage, i.e.\ shifted by
the difference between the mean simulated and mean true storage of its store (see text). The shaded band is the range of
storage the true system visits (0.5--99.5 percentiles); outside it the data say nothing about the curve.}
\label{fig:laws}\end{figure}
""")
rr = {w: ex["fits"][w]["laws"] for w in W}
L(r"""\Cref{fig:laws} overlays the learned and the true laws. Within the visited range, the root-mean-square difference
between learned and true law, relative to the range of the true flux, is """ +
  "; ".join(f"{LAB[w]}: " + ", ".join(f"{100*rr[w][k]['rel_rmse_shifted']:.0f}\\%" for k in ["ET(R0)", "R0->outlet", "R0->R1", "R1->outlet", "R1->R0"]) for w in W)
  + r""" (ET, quickflow, percolation, baseflow, capillary rise).

Three points stand out. First, ET, quickflow and the \emph{net} exchange between the stores are recovered although
only their sum at the outlet was fitted, and so is the direction of the exchange: the true net flow is upward
(capillary rise exceeding percolation) on """ + f"{100*ex['fits'][W[0]]['flux_series']['net exchange']['frac_up_true']:.0f}" + r"""\% of days, and the
fits give """ + ", ".join(f"{100*ex['fits'][w]['flux_series']['net exchange']['frac_up_learned']:.0f}\\%" for w in W) + r""" for """ + ", ".join(LAB[w] for w in W) + r""".
Baseflow, the slow response partly confounded with the tail of quickflow, is recovered less well.
Second, the two opposite exchange fluxes are not separately identified. The fits send less water both down and up
than the truth (capillary rise """ + ", ".join(f"{ex['fits'][w]['flux_series']['R1->R0']['mean_learned']:.0f}" for w in W) + f" against {ex['fits'][W[0]]['flux_series']['R1->R0']['mean_true']:.0f}" + r"""\,mm\,yr$^{-1}$)
with nearly the right difference. Both enter the water balance only through their difference, so outlet discharge
constrains the net exchange but hardly its split into gross fluxes (the true capillary rise also varies little in
time, so its NSE is strongly negative). Separating the two needs an observation of one of the
stores (soil moisture or groundwater level), which enters the objective as an extra term. The log-discharge term,
which gives more weight to the low flows of the dry periods in which the exchange reverses, brings both gross fluxes
closer to the truth.
Third, the groundwater \emph{level} is not identified: the simulated $S_1$ tracks the true one in time (correlation
about """ + f"{np.mean([ex['fits'][w]['storages']['S1']['r'] for w in W]):.2f}" + r""") but with a lower mean. Only changes of storage enter the balance, so a store that
never empties is determined only up to a constant ``dead'' storage below the range it visits, and the learned laws of
that store are correspondingly shifted along the storage axis. This is a property of the problem, not of the method,
and it is why the comparison of laws is made after the shift. The flux series, which do not depend on the offset,
are the identifiable quantity, and among them the net exchange rather than its two gross parts.
""")
open(os.path.join(OUTDIR, "example_text.tex"), "w").write("".join(lines))
print("wrote", os.path.join(OUTDIR, "example_text.tex"))
