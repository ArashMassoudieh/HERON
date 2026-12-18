"""Sligo Creek case for the preprint: the fitted log-Q model (results/sligo_logq), its
scores by period, one figure, and preprint/sligo_text.tex.

usage (from this folder): python3 make_sligo.py
Implicit scheme only. The structure is the one selected in results/sligo_logq; this script
does not refit anything.
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "code"))
from resnet.model import ReservoirNet, Config, edge_flux, ET  # noqa: E402
from resnet.store import load_results  # noqa: E402
from resnet.growth import evaluate  # noqa: E402
from sligo_dataset import load_sligo  # noqa: E402

RUN = os.path.join(ROOT, "results", "sligo_logq")
OUT = os.path.join(HERE, "..")
FIG = os.path.join(OUT, "figures")
res = load_results(RUN)
a = json.load(open(os.path.join(RUN, "results.json")))["args"]
assert a["objective"] == "lognse" and a["substeps"] == 1
data = load_sligo(os.path.join(ROOT, "data", "sligo_hourly.npz"))
cfg = Config(scheme="implicit", substeps=1, s_ref=a["s_ref"], q_ref=a["q_ref"], objective="lognse")
st, theta = res["final"]["structure"], res["final"]["theta"]
model = ReservoirNet(st, cfg)
fm, Q, S, F = evaluate(st, cfg, data, theta)
assert fm["n_negative_storage"] == 0
t = data["time"]
scored = data["masks"]["train"] | data["masks"]["val"] | data["masks"]["test"]
Qo = np.where(scored, data["Qobs"], np.nan)
share = model.rain_b(theta)[0]
th = model.split(theta)
after = t >= np.datetime64("2015-01-01")
ann = {e.label(): 8760 * float(F[after, j].mean()) for j, e in enumerate(st.edges)}
P_ann = 8760 * float(data["P"][after].mean()); PET_ann = 8760 * float(data["PET"][after].mean())
Qo_ann = 8760 * float(np.nanmean(Qo[after])); Q_ann = 8760 * float(Q[after].mean())

plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "xtick.color": "#444444", "ytick.color": "#444444"})
OBS, MOD = "#191919", "#257de0"

fig = plt.figure(figsize=(7.2, 5.2))
gs = fig.add_gridspec(2, 5, height_ratios=[1.3, 1])
ax = fig.add_subplot(gs[0, :])
win = (t >= np.datetime64("2015-01-01")) & (t < np.datetime64("2019-01-01"))
ii = np.where(win)[0]; nd = len(ii) // 24
dd = t[ii[:nd * 24]].reshape(nd, 24)[:, 0].astype("datetime64[D]")
qo_d = np.nanmean(Qo[ii[:nd * 24]].reshape(nd, 24), 1)
ax.plot(dd, qo_d, color=OBS, lw=0.7, label="measured")
ax.plot(dd, Q[ii[:nd * 24]].reshape(nd, 24).mean(1), color=MOD, lw=0.7, label=r"HERON, fitted on $\log Q$")
ax.set_yscale("log"); ax.set_ylabel("daily mean Q (mm h$^{-1}$)")
PER = [("calibration", "2015-01-01", "2017-01-01", "#ffffff"), ("validation", "2017-01-01", "2018-01-01", "#ececec"),
       ("test", "2018-01-01", "2019-01-01", "#d9d9d9")]
top = np.nanmax(qo_d) * 3
for name, t0, t1, col in PER:
    ax.axvspan(np.datetime64(t0), np.datetime64(t1), color=col, lw=0, zorder=0)
    ax.text(np.datetime64(t0) + (np.datetime64(t1) - np.datetime64(t0)) // 2, top, name, ha="center", va="top", fontsize=8, color="#444444")
ax.set_ylim(top=top * 1.6)
ax.set_xlim(np.datetime64("2015-01-01"), np.datetime64("2019-01-01"))
loc = mdates.YearLocator(); ax.xaxis.set_major_locator(loc); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_title("(a) daily means of the hourly series", fontsize=8.5, loc="left")
ax.legend(frameon=False, fontsize=7.5, loc="lower right", bbox_to_anchor=(1.0, 0.98), ncol=2)
ax = fig.add_subplot(gs[1, 0])
ok = data["masks"]["test"] & np.isfinite(Qo)
ex = 100 * (np.arange(1, ok.sum() + 1) - 0.5) / ok.sum()
ax.semilogy(ex, np.sort(Qo[ok])[::-1], color=OBS, lw=1.0)
ax.semilogy(ex, np.sort(Q[ok])[::-1], color=MOD, lw=1.0)
ax.set_xlabel("% of hours exceeded"); ax.set_ylabel("hourly Q (mm h$^{-1}$)")
ax.set_title("(b) duration, test", fontsize=8, loc="left")
names = {"ET(R0)": "ET per unit PET", "R0->outlet": r"$S_0\to$ outlet", "R1->outlet": r"$S_1\to$ outlet",
         "R1->deep loss": r"$S_1\to$ deep loss"}
for j, e in enumerate(st.edges):
    ax = fig.add_subplot(gs[1, j + 1])
    lo, hi = np.percentile(S[after, e.src], [0.5, 99.5])
    s = np.linspace(0, hi * 1.1, 300)
    f = edge_flux(th[j], e.kind, s, np.ones_like(s), cfg)[0]
    ax.axvspan(lo, hi, color="#f0f0f0", lw=0)
    ax.plot(s, f, color=MOD, lw=1.4)
    ax.set_title(("(c) " if j == 0 else "") + names.get(e.label(), e.label()), fontsize=8, loc="left")
    ax.set_xlabel(f"$S_{e.src}$ (mm)")
    if j == 0: ax.set_ylabel("flux (mm h$^{-1}$)")
    ax.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "sligo.pdf")); plt.close(fig)

PRETTY = {"ET(R0)": "ET", "R0->outlet": r"$S_0\to$ outlet", "R1->outlet": r"$S_1\to$ outlet", "R1->deep loss": r"$S_1\to$ deep loss"}
tex = lambda k: k.replace("->", r"$\to$")
rows = "".join(f"{lab} & {fm[k]['lognse']:.3f} & {fm[k]['nse']:.3f} & {fm[k]['kge']:.3f} & {fm[k]['pbias']:+.1f}\\\\\n"
               for lab, k in [("calibration 2015--2016", "train"), ("validation 2017", "val"), ("test 2018", "test")])
T = rf"""\subsection{{Data and set-up}}
Sligo Creek near Takoma Park, Maryland (USGS 01650800, 16.7\,km$^2$) is a small suburban catchment with a fast,
flashy storm response and sustained baseflow. Forcing is hourly basin-mean precipitation from the NOAA Analysis of
Record for Calibration (AORC) and gridMET reference evapotranspiration (daily, spread evenly over the hours) as PET;
discharge is the hourly mean of the USGS instantaneous record, converted to depth over the catchment. Over 2015--2018
rainfall is {P_ann:.0f}\,mm\,yr$^{{-1}}$, reference ET {PET_ann:.0f}\,mm\,yr$^{{-1}}$ and measured runoff
{Qo_ann:.0f}\,mm\,yr$^{{-1}}$. October 2012 to December 2014 is spin-up (simulated, not scored), 2015--2016 calibration,
2017 validation and 2018 test. Hours without discharge are left out of the loss and the scores. The model runs in
pure simulation from rain and PET; it never sees observed discharge.

We fit with $\rho=1$, i.e.\ on $\log(Q+\epsilon)$ (a log-normal error model), which suits the many orders of magnitude
spanned by hourly flow in a flashy catchment. The step is $\Delta t=\Delta t_{{\mathrm{{obs}}}}=1$\,h with no substeps,
$s_{{\mathrm{{ref}}}}={a['s_ref']:g}$\,mm, $q_{{\mathrm{{ref}}}}={a['q_ref']:g}$\,mm\,h$^{{-1}}$, $H=4$, and weights are fitted by L-BFGS-B
from {a['starts']} random starts, keeping the lowest training loss. The structure is
the one selected by the structure search of the companion paper, which used the validation year; here it is
taken as given. It has two stores: rain is split between a soil store $S_0$ (share {100*share[0]:.0f}\%), which loses
water to ET and drains to the outlet, and a second store $S_1$ (share {100*share[1]:.0f}\%), which drains to the outlet and
to a deep loss. With five rain-share and flux networks this is {model.n_params} parameters, including the rain-share logit
of \cref{{app:rain}}. One evaluation of loss and gradient over the
$\approx5.5\times10^4$ hourly steps takes a fraction of a second on one core.

\subsection{{Results}}
\begin{{table}}[h]\centering\small
\begin{{tabular}}{{lcccc}}\toprule
period & log-NSE & NSE & KGE & PBIAS (\%)\\\midrule
{rows}\bottomrule\end{{tabular}}
\caption{{Sligo Creek, hourly scores of the model fitted on $\log Q$ ($\rho=1$).}}\label{{tab:sligo}}\end{{table}}

\begin{{figure}}[t]\centering\includegraphics[width=\linewidth]{{figures/sligo.pdf}}
\caption{{Sligo Creek. (a) Measured and simulated discharge over the calibration (2015--2016), validation (2017) and
test (2018) periods, shaded (daily means of the hourly series, log scale).
(b) Hourly flow-duration curves in the test year. (c) The learned laws; shading marks the range of storage visited in
2015--2018.}}\label{{fig:sligo}}\end{{figure}}

\Cref{{tab:sligo}} and \cref{{fig:sligo}} summarize the fit. The log-NSE is {fm['train']['lognse']:.2f} in calibration and
{fm['test']['lognse']:.2f} in the test year: recessions and low flows, which the log objective weights, are reproduced
well, and the flow-duration curve follows the measured one over most of its range. The NSE of $Q$ is lower
({fm['test']['nse']:.2f} in the test year): with $\rho=1$ the objective gives little weight to the hourly storm peaks, and the
peaks are underestimated. A smaller $\rho$ trades low-flow skill for peak skill; the choice is a modeling decision
that the blended objective of \cref{{sec:objective}} exposes as a single number. Every storage stays non-negative over
the whole record, as guaranteed for any weights (\cref{{prop:wellposed}}).

The learned laws (\cref{{fig:sligo}}c) have recognizable hydrological shapes. ET per unit PET rises quickly at low soil
storage, levels off, and rises again near the top of the visited range. Drainage of $S_0$ is threshold-like: almost
nothing until the store is nearly full, then a steep rise, which is how the fast storm response is produced. Drainage of
$S_1$ is convex and its deep loss close to linear. Mean annual fluxes over 2015--2018 are (mm\,yr$^{{-1}}$):
{"; ".join(f"{PRETTY[k]} {v:.0f}" for k, v in ann.items())}. Simulated runoff ({Q_ann:.0f}\,mm\,yr$^{{-1}}$) is below
measured runoff ({Qo_ann:.0f}\,mm\,yr$^{{-1}}$; PBIAS between {min(fm[k]['pbias'] for k in ['train','val','test']):.0f}\% and
{max(fm[k]['pbias'] for k in ['train','val','test']):.0f}\%), because the log objective weights relative rather than
absolute errors and the volume term is light. The deep loss is large; it should be read as the part of the water
balance that rain, reference ET and outlet discharge cannot close (including forcing bias and water leaving the
catchment below the gauge), not as a measured process. Separating it from ET would need an independent ET or storage
observation, which enters the objective as an extra term (\cref{{sec:discussion}}).

The test year was not used for fitting or for choosing the structure, but it was inspected while the method was being
developed, so it is not a strictly untouched hold-out.
"""
open(os.path.join(OUT, "sligo_text.tex"), "w").write(T)
print(json.dumps({k: fm[k] for k in ["train", "val", "test"]}, indent=0)[:600]); print(ann, share)
