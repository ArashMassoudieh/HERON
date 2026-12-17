"""LaTeX section comparing the selected reservoir networks of several basins.
Runs contrast/code/compare_figures.py for the figures, then writes latex/basins_section.tex.
usage: python3 basins_section.py LATEX_DIR"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LX = sys.argv[1]
FIG = os.path.join(LX, "figures", "basins")
BASINS = [  # label, results dir, data, gage, area, setting
    ("Sligo Creek", "results/sligo_logq", "data/sligo_hourly.npz", "01650800", 16.7, "urban, Maryland Piedmont"),
    ("Cattail Creek", "contrast/results/usgs01591400", "contrast/data/usgs01591400_hourly.npz", "01591400", 59.5,
     "rural and agricultural, Maryland Piedmont"),
    ("Little River", "contrast/results/usgs11481200", "contrast/data/usgs11481200_hourly.npz", "11481200", 106.6,
     "forested, coastal northern California (rain-dominated)"),
]
BASINS = [b for b in BASINS if os.path.exists(os.path.join(ROOT, b[1], "results.pkl"))]
subprocess.run([sys.executable, os.path.join(ROOT, "contrast", "code", "compare_figures.py"), FIG]
               + [f"{b[0]}:{os.path.join(ROOT, b[1])}:{os.path.join(ROOT, b[2])}" for b in BASINS],
               check=True, stdout=subprocess.DEVNULL, env=dict(os.environ, OMP_NUM_THREADS="2"))
tab = {t["basin"]: t for t in json.load(open(os.path.join(FIG, "comparison.json")))}
f3 = lambda x: f"{x:.2f}"
tx = lambda s: s.replace("->", r"$\to$")
names = ", ".join(b[0] for b in BASINS[:-1]) + " and " + BASINS[-1][0]
L = [r"""\section{Three watersheds}\label{sec:basins}
The same code, settings and growth procedure (log-$Q$ objective, %s; Section~\ref{sec:sligo}) were applied
to %d basins with different character. Forcing is built the same way for all of them: AORC hourly rain
averaged over the basin, gridMET reference ET spread over the day, and USGS hourly discharge as runoff depth;
calibration 2015--2016, validation 2017, test 2018, with spin-up from October 2012.
\begin{table}[h]\centering\small
\begin{tabular}{llrl}\toprule
basin & USGS gage & area (km$^2$) & setting\\\midrule
""" % ("implicit scheme, $\\Delta t=1$\\,h, 6 starts, $\\delta=0.005$", len(BASINS))]
for b in BASINS:
    L.append(f"{b[0]} & {b[3]} & {b[4]:.1f} & {b[5]}\\\\\n")
L.append(r"""\bottomrule\end{tabular}\caption{Basins.}\label{tab:basins}\end{table}

\subsection{Selected structures and skill}
\begin{table}[h]\centering\small
\begin{tabular}{lccccccc}\toprule
 & & \multicolumn{3}{c}{log-NSE} & \multicolumn{3}{c}{NSE}\\\cmidrule(lr){3-5}\cmidrule(lr){6-8}
basin & stores / fluxes & cal. & val. & test & cal. & val. & test\\\midrule
""")
for b in BASINS:
    t = tab[b[0]]; m = t["metrics"]
    nst = int(t["structure"].split(" ")[0]); nfl = t["structure"].split(":", 1)[1].split(";")[0].count(",") + 1
    L.append(f"{b[0]} & {nst} / {nfl} & " + " & ".join(f3(m[k]["lognse"]) for k in ["train", "val", "test"]) + " & "
             + " & ".join(f3(m[k]["nse"]) for k in ["train", "val", "test"]) + "\\\\\n")
L.append(r"""\bottomrule\end{tabular}
\caption{Selected models, hourly scores by period (pure simulation from rain and PET).}\label{tab:basins-skill}\end{table}
\begin{table}[h]\centering\small
\begin{tabular}{lp{0.62\linewidth}}\toprule
basin & growth path (validation log-NSE gain) and selected structure\\\midrule
""")
for b in BASINS:
    t = tab[b[0]]
    L.append(f"{b[0]} & {tx('; '.join(t['growth']))}. \\emph{{{tx(t['structure'])}}}\\\\\n")
L.append(r"""\bottomrule\end{tabular}\caption{Growth paths.}\label{tab:basins-growth}\end{table}
\begin{table}[h]\centering\small
\begin{tabular}{lrrrrl}\toprule
basin & $P$ & PET & $Q_{\mathrm{obs}}$ & $Q_{\mathrm{obs}}/P$ & modelled fluxes (mm\,yr$^{-1}$)\\\midrule
""")
for b in BASINS:
    t = tab[b[0]]
    fl = ", ".join(f"{tx(k)} {v:.0f}" for k, v in t["annual_mm"].items())
    L.append(f"{b[0]} & {t['P_mm']:.0f} & {t['PET_mm']:.0f} & {t['Qobs_mm']:.0f} & {t['Qobs_mm']/t['P_mm']:.2f} & \\parbox[t]{{0.42\\linewidth}}{{{fl}}}\\\\\n")
L.append(r"""\bottomrule\end{tabular}\caption{Mean annual water balance, 2015--2018 (mm\,yr$^{-1}$).}\label{tab:basins-wb}\end{table}
""")
for fn, cap in [("hydrographs_all_periods.png", "Modelled and measured discharge, calibration (2015--2016), validation (2017) and test (2018); vertical lines separate the periods."),
                ("hydrographs_test2018.png", "Test year 2018 and the largest test event in each basin."),
                ("storage_discharge.png", "Learned storage--outflow relations of the selected models."),
                ("storages.png", "Simulated storages.")]:
    if os.path.exists(os.path.join(FIG, fn)):
        L.append(r"""\begin{figure}[h]\centering\includegraphics[width=\linewidth]{figures/basins/%s}
\caption{%s}\label{fig:basins-%s}\end{figure}
""" % (fn, cap, {"hydrographs_all_periods.png": "periods", "hydrographs_test2018.png": "test", "storage_discharge.png": "sq", "storages.png": "storages"}[fn]))
txt = os.path.join(ROOT, "results", "basins_text.tex")
if os.path.exists(txt):
    L.append(open(txt).read())
open(os.path.join(LX, "basins_section.tex"), "w").write("".join(L))
print("basins:", names)
