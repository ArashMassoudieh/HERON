"""Compare Sligo Creek fits with different weights on the log-Q error term.
usage: python3 hybrid_compare.py DATA.npz LATEX_DIR w:RESULTS_DIR [w:RESULTS_DIR ...] [--sw structure_weight.json]
Writes LATEX_DIR/figures/sligo_hybrid.pdf, LATEX_DIR/hybrid_section.tex and prints a JSON summary."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from resnet.model import ReservoirNet, Config
from resnet.store import load_results
from resnet.growth import evaluate
from sligo_dataset import load_sligo

argv = sys.argv[1:]
SW = None
if "--sw" in argv:
    i = argv.index("--sw"); SW = argv[i + 1]; del argv[i:i + 2]
D, LX = argv[0:2]
data = load_sligo(D)
t = data["time"]
runs = []
for spec in argv[2:]:
    w, R = spec.split(":", 1); w = float(w)
    res = load_results(R); js = json.load(open(os.path.join(R, "results.json")))
    a = js["args"]
    cfg = Config(scheme="implicit", substeps=a["substeps"], s_ref=a["s_ref"], q_ref=a["q_ref"],
                 objective=a.get("objective", "nse"), log_weight=a.get("log_weight", 0.5))
    fin = res["final"]
    met, Q, S, F = evaluate(fin["structure"], cfg, data, fin["theta"])
    runs.append(dict(w=w, met=met, Q=Q, st=fin["structure"], p=ReservoirNet(fin["structure"], cfg).n_params,
                     expl=js["scheme_comparison"]["explicit"]["metrics"]["test"]["nse"]))
runs.sort(key=lambda r: r["w"])
Qo_all = data["Qobs"]


def segs(key):
    mk = data["masks"][key] & np.isfinite(Qo_all)
    return mk


def flow_bias(q, qo):
    """FHV: % bias of the highest 2% of hours; FLV: % bias of the lowest 30% of hours (sorted flows)."""
    qs, os_ = np.sort(q)[::-1], np.sort(qo)[::-1]
    n = len(qs); hi = slice(0, max(1, int(0.02 * n))); lo = slice(int(0.7 * n), n)
    fhv = 100 * (qs[hi].sum() - os_[hi].sum()) / os_[hi].sum()
    flv = 100 * (qs[lo].sum() - os_[lo].sum()) / os_[lo].sum()
    return fhv, flv


def event_peaks(q, qo, mk, k=10, sep=72):
    """Ratio simulated/observed peak for the k largest separated observed peaks in the mask."""
    idx = np.where(mk)[0]; order = idx[np.argsort(-qo[idx])]
    picked = []
    for i in order:
        if all(abs(i - j) > sep for j in picked):
            picked.append(i)
        if len(picked) == k:
            break
    r = [q[max(0, i - 6):i + 7].max() / qo[i] for i in picked]
    return float(np.median(r)), picked


for r in runs:
    r["flows"] = {}
    for key in ["train", "val", "test"]:
        mk = segs(key)
        fhv, flv = flow_bias(r["Q"][mk], Qo_all[mk])
        pk, picked = event_peaks(r["Q"], Qo_all, mk)
        r["flows"][key] = dict(fhv=fhv, flv=flv, peak_ratio=pk)

# figure: 2018 daily (log), largest event (log), flow duration (log)
FIG = os.path.join(LX, "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
cmap = plt.get_cmap("viridis")
col = {r["w"]: cmap(0.9 * r["w"]) for r in runs}
fig = plt.figure(figsize=(7.4, 7.0))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
ax0 = fig.add_subplot(gs[0, :]); ax1 = fig.add_subplot(gs[1, 0]); ax2 = fig.add_subplot(gs[1, 1])
te = (t >= np.datetime64("2018-01-01")) & (t < np.datetime64("2019-01-01"))
idx = np.where(te)[0]; nd = len(idx) // 24
dm = lambda x: np.nanmean(x[idx[:nd * 24]].reshape(nd, 24), 1)
Qo = np.where(segs("test"), Qo_all, np.nan)
ax0.plot(np.arange(nd), dm(Qo), color="#222", lw=1.1, label="observed")
for r in runs:
    ax0.plot(np.arange(nd), dm(r["Q"]), color=col[r["w"]], lw=0.8,
             label=f"w = {r['w']:g} (NSE {r['met']['test']['nse']:.2f}, log-NSE {r['met']['test']['lognse']:.2f})")
ax0.set_yscale("log"); ax0.set_xlabel("day of 2018 (test)"); ax0.set_ylabel("daily mean Q (mm/h)")
ax0.legend(frameon=False, fontsize=7, ncol=2)
k = idx[np.nanargmax(Qo[idx])]; w_ = slice(k - 24, k + 72); hrs = np.arange(-24, 72)
ax1.plot(hrs, Qo[w_], color="#222", lw=1.2)
for r in runs:
    ax1.plot(hrs, r["Q"][w_], color=col[r["w"]], lw=0.9)
ax1.set_yscale("log"); ax1.set_xlabel(f"hours from peak ({str(t[k])[:10]})"); ax1.set_ylabel("Q (mm/h)")
ax1.set_title("largest 2018 event", fontsize=8.5)
mk = segs("test"); n = mk.sum(); ex = 100 * (np.arange(1, n + 1) - 0.5) / n
ax2.semilogy(ex, np.sort(Qo_all[mk])[::-1], color="#222", lw=1.1)
for r in runs:
    ax2.semilogy(ex, np.sort(r["Q"][mk])[::-1], color=col[r["w"]], lw=0.9)
ax2.set_xlabel("% of hours exceeded"); ax2.set_ylabel("hourly Q (mm/h)"); ax2.set_title("2018 flow duration", fontsize=8.5)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "sligo_hybrid.pdf")); fig.savefig(os.path.join(FIG, "sligo_hybrid.png"), dpi=160)
plt.close(fig)

f2 = lambda x: f"{x:.2f}"
L = [r"""\subsection{Blending the normal and log-normal error models}\label{sec:sligo-hybrid}
The two objectives above embody two error models. Squared errors in $Q$ (normal errors) are dominated
by the largest flows and reproduce peaks best, which matters for flood and design applications. Squared
errors in $\log Q$ (log-normal, i.e.\ multiplicative, errors) weight every flow level by its relative
error and reproduce baseflow and recessions best, which matters for low-flow, water-supply and
water-quality applications. The hybrid objective lets the user choose between them,
$\mathcal L=(1-w)(1-\mathrm{NSE}_Q)+w\,(1-\mathrm{NSE}_{\log Q})+$ the volume term (Appendix~\ref{app:loss},
where $w$ is written $\rho$), and the growth step is accepted on the same blend of validation scores. The
gradient changes only through $\ell_n$, so the adjoint machinery is untouched. Table~\ref{tab:hybrid} and
Figure~\ref{fig:hybrid} compare $w=0$ (pure $Q$), $0.3$, $0.7$ and $1$ (pure $\log Q$) on Sligo Creek; each is
a complete growth run with the same settings.
\begin{table}[h]\centering\small
\resizebox{\linewidth}{!}{\begin{tabular}{cclcccccccc}\toprule
 & & & \multicolumn{2}{c}{validation 2017} & \multicolumn{6}{c}{test 2018}\\\cmidrule(lr){4-5}\cmidrule(lr){6-11}
$w$ & params & selected structure & NSE & log-NSE & NSE & log-NSE & KGE & PBIAS & peak ratio & FLV (\%)\\\midrule
"""]
for r in runs:
    m = r["met"]; fl = r["flows"]["test"]
    stx = r["st"].describe().split(":", 1)
    short = f"{r['st'].n_res} stores, {len(r['st'].edges)} fluxes"
    L.append(f"{r['w']:g} & {r['p']} & {short} & {f2(m['val']['nse'])} & {f2(m['val']['lognse'])} & {f2(m['test']['nse'])} & "
             f"{f2(m['test']['lognse'])} & {f2(m['test']['kge'])} & {m['test']['pbias']:+.0f} & {fl['peak_ratio']:.2f} & {fl['flv']:+.0f}\\\\\n")
L.append(r"""\bottomrule\end{tabular}}
\caption{Sligo Creek fitted with weight $w$ on the log-$Q$ term. Peak ratio: median of simulated/observed
peak over the ten largest separated 2018 events. FLV: bias of the lowest 30\% of hourly flows on the
flow-duration curve (negative = too low).}\label{tab:hybrid}\end{table}
\begin{figure}[h]\centering\includegraphics[width=\linewidth]{figures/sligo_hybrid.pdf}
\caption{Sligo Creek, test year 2018, for the four weights (colour: $w$ from 0, dark, to 1, light). Top: daily
means. Bottom left: the largest event, hourly. Bottom right: hourly flow-duration curves.}\label{fig:hybrid}\end{figure}
""")
# choosing w on validation: a fixed score that does not depend on w
L.append(r"""\paragraph{Choosing $w$ on validation.} To choose $w$ without the test year, each growth run is scored
on 2017 with a fixed criterion that does not depend on $w$, the mean of NSE and log-NSE:
\begin{center}\small\begin{tabular}{l""" + "c" * len(runs) + r"""}\toprule
$w$ & """ + " & ".join(f"{r['w']:g}" for r in runs) + r"""\\\midrule
validation score & """ + " & ".join(f"{(r['met']['val']['nse'] + r['met']['val']['lognse']) / 2:.2f}" for r in runs) + r"""\\
test score (same criterion) & """ + " & ".join(f"{(r['met']['test']['nse'] + r['met']['test']['lognse']) / 2:.2f}" for r in runs) + r"""\\
\bottomrule\end{tabular}\end{center}
""")
if SW:
    sw = json.load(open(SW)); rows = sw["rows"]
    names = list(sw["structures"].keys()); Ws = sorted({r["w"] for r in rows})
    lab = {"S2q": "2 stores (from $w=0$)", "S2log": "2 stores (from $w=1$)", "S3": "3 stores (from $w=0.7$)", "S4": "4 stores (from $w=0.3$)"}
    L.append(r"""\paragraph{Structure versus weight.} In the growth runs the weight and the structure change together.
Table~\ref{tab:sw} separates them: each of the four selected structures is refitted at each weight from
%d cold random starts. Entries are test NSE / test log-NSE of the start with the lowest training loss, and
in brackets the range of test NSE over the starts.
\begin{table}[h]\centering\small
\resizebox{\linewidth}{!}{\begin{tabular}{l""" % sw["starts"] + "c" * len(Ws) + r"""}\toprule
structure & """ + " & ".join(f"$w={w:g}$" for w in Ws) + r"""\\\midrule
""")
    for n in names:
        cells = []
        for w in Ws:
            rr = [r for r in rows if r["structure"] == n and r["w"] == w]
            b = min(rr, key=lambda r: r["train_loss"]); tn = [r["test_nse"] for r in rr]
            cells.append(f"{b['test_nse']:.2f} / {b['test_lognse']:.2f} \\,[{min(tn):.2f}--{max(tn):.2f}]")
        L.append(lab.get(n, n) + " & " + " & ".join(cells) + "\\\\\n")
    L.append(r"""\bottomrule\end{tabular}}
\caption{Sligo Creek, test 2018: each selected structure refitted at each weight. Test NSE / log-NSE of the
best-training start; brackets: range of test NSE over the starts.}\label{tab:sw}\end{table}
""")
L.append("HYBTEXT\n")
txt = os.path.join(os.path.dirname(LX.rstrip("/")), "results", "hybrid_text.tex")
out = "".join(L).replace("HYBTEXT\n", open(txt).read() if os.path.exists(txt) else "")
open(os.path.join(LX, "hybrid_section.tex"), "w").write(out)
print(json.dumps([dict(w=r["w"], p=r["p"], structure=r["st"].describe(), explicit_test_nse=r["expl"],
                       **{f"{k}_{x}": round(r["met"][k][x], 3) for k in ["train", "val", "test"] for x in ["nse", "lognse", "kge", "pbias"]},
                       **{f"{k}_{x}": round(r["flows"][k][x], 2) for k in ["train", "val", "test"] for x in ["fhv", "flv", "peak_ratio"]})
                  for r in runs], indent=1))
