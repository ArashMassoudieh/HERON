"""Figures 1, 4, 5 and 6 of the AWR paper, drawn from the selected models.

Usage (from the repository root):  python3 code/figures/make_paper_figures.py
Writes figures/synthetic.pdf, figures/basins_periods.pdf, figures/sligo_periods.pdf and
figures/storage_discharge.pdf, and prints the numbers quoted in the text (scores, annual fluxes, local
exponents of the storage-discharge laws) as JSON.
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

H = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
sys.path.insert(0, os.path.join(H, "code"))
from resnet.model import ReservoirNet, Config, edge_flux, OUT, INT, LOSS, ET   # noqa: E402
from resnet.store import load_results                                     # noqa: E402
from resnet.growth import evaluate                                        # noqa: E402
from resnet.synthetic import make_dataset, TRUE_LAWS                      # noqa: E402
from sligo_dataset import load_sligo                                      # noqa: E402

FIG = os.path.join(H, "figures")
# Okabe-Ito colours (colour-blind safe)
K, BLUE, ORANGE, GREEN, VERM, SKY = "#000000", "#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
BASINS = [("Sligo Creek (urban)", "results/twoway/sligo_w1", "data/sligo_hourly.npz"),
          ("Cattail Creek (rural)", "results/twoway/usgs01591400_w1", "contrast/data/usgs01591400_hourly.npz"),
          ("Little River (forested)", "results/twoway/usgs11481200_w1", "contrast/data/usgs11481200_hourly.npz")]
out = {}


def letter(ax, c, x=-0.12, y=1.04):
    ax.text(x, y, c, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


def load(R, D):
    res = load_results(os.path.join(H, R)); a = res["args"]; data = load_sligo(os.path.join(H, D))
    cfg = Config(scheme="implicit", substeps=a["substeps"], s_ref=a["s_ref"], q_ref=a["q_ref"],
                 objective=a.get("objective", "nse"), log_weight=a.get("log_weight", 0.5))
    fin = res["final"]
    met, Q, S, F = evaluate(fin["structure"], cfg, data, fin["theta"])
    return dict(res=res, data=data, cfg=cfg, fin=fin, met=met, Q=Q, S=np.asarray(S), F=np.asarray(F))


B = [dict(lab=lab, **load(R, D)) for lab, R, D in BASINS]

# ------------------------------------------------------------------ Fig. 5: all periods, three basins
fig, axs = plt.subplots(3, 1, figsize=(7.2, 6.0))
for r, (ax, b) in enumerate(zip(axs, B)):
    t, d = b["data"]["time"], b["data"]
    allm = d["masks"]["train"] | d["masks"]["val"] | d["masks"]["test"]
    ii = np.where(t >= np.datetime64("2015-01-01"))[0]; nd = len(ii) // 24; ii = ii[:nd * 24]
    dd = t[ii].reshape(nd, 24)[:, 0]
    with np.errstate(all="ignore"):
        qo = np.nanmean(np.where(allm, d["Qobs"], np.nan)[ii].reshape(nd, 24), 1)
    qs = b["Q"][ii].reshape(nd, 24).mean(1)
    ax.plot(dd, qo, color=K, lw=0.7, label="observed")
    ax.plot(dd, qs, color=ORANGE, lw=0.7, label="simulated")
    for y in ("2017-01-01", "2018-01-01"):
        ax.axvline(np.datetime64(y), color="#777777", lw=0.6, ls=":")
    ax.set_yscale("log"); ax.set_ylabel("daily mean Q (mm h$^{-1}$)")
    ax.set_title(b["lab"], loc="left")
    loc = mdates.YearLocator(); ax.xaxis.set_major_locator(loc); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    top = ax.get_ylim()[1]
    for x0, x1, txt in (("2015-01-01", "2017-01-01", "calibration"), ("2017-01-01", "2018-01-01", "validation"),
                        ("2018-01-01", "2019-01-01", "test")):
        xm = np.datetime64(x0) + (np.datetime64(x1) - np.datetime64(x0)) / 2
        ax.text(xm, 0.98, txt, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7, color="#555555")
    letter(ax, "abc"[r], x=-0.08)
    if r == 0:
        ax.legend(loc="lower left", ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "basins_periods.pdf")); plt.close(fig)
out["periods"] = {b["lab"]: {p: {k: round(float(b["met"][p][k]), 3) for k in ("nse", "lognse", "kge", "pbias")}
                             for p in ("train", "val", "test")} for b in B}

# ------------------------------------------------------------------ Fig. 6: Sligo Creek periods + flow duration
b = B[0]; d = b["data"]; t = d["time"]
Qo = np.where(d["masks"]["train"] | d["masks"]["val"] | d["masks"]["test"], d["Qobs"], np.nan)
PER = [("Calibration 2015–2016", "train", (2015, 2017)), ("Validation 2017", "val", (2017, 2018)),
       ("Test 2018", "test", (2018, 2019))]
fig, axs = plt.subplots(3, 2, figsize=(7.2, 6.6), gridspec_kw=dict(width_ratios=[3.0, 1]))
for r, (lab, key, yrs) in enumerate(PER):
    win = (t >= np.datetime64(f"{yrs[0]}-01-01")) & (t < np.datetime64(f"{yrs[1]}-01-01"))
    ii = np.where(win)[0]; nd = len(ii) // 24; ii = ii[:nd * 24]
    dd = t[ii].reshape(nd, 24)[:, 0]
    with np.errstate(all="ignore"):
        qo = np.nanmean(Qo[ii].reshape(nd, 24), 1)
    qs = b["Q"][ii].reshape(nd, 24).mean(1)
    ax = axs[r, 0]
    ax.plot(dd, qo, color=K, lw=0.7, label="observed")
    ax.plot(dd, qs, color=ORANGE, lw=0.7, label="simulated")
    ax.set_yscale("log"); ax.set_ylabel("daily mean Q (mm h$^{-1}$)")
    loc = mdates.AutoDateLocator(maxticks=8); ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    ax.set_title(lab, loc="left")
    letter(ax, "ace"[r], x=-0.1)
    if r == 0:
        ax.legend(loc="lower left", ncol=2)
    ax2 = axs[r, 1]
    ok = d["masks"][key] & np.isfinite(Qo)
    ex = 100 * (np.arange(1, ok.sum() + 1) - 0.5) / ok.sum()
    ax2.semilogy(ex, np.sort(Qo[ok])[::-1], color=K, lw=0.9)
    ax2.semilogy(ex, np.sort(b["Q"][ok])[::-1], color=ORANGE, lw=0.9)
    ax2.set_xlabel("hours exceeded (%)"); ax2.set_ylabel("hourly Q (mm h$^{-1}$)")
    ax2.set_title("flow duration", loc="left")
    letter(ax2, "bdf"[r], x=-0.35)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "sligo_periods.pdf")); plt.close(fig)

# ------------------------------------------------------------------ Fig. 7: storage-discharge laws
STYLE = [BLUE, VERM, GREEN, ORANGE]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
out["laws"] = {}
for c, (ax, b) in enumerate(zip(axs, B)):
    st, cfg = b["fin"]["structure"], b["cfg"]
    net = ReservoirNet(st, cfg); th = net.split(b["fin"]["theta"])
    d = b["data"]; allm = d["masks"]["train"] | d["masks"]["val"] | d["masks"]["test"]
    S = b["S"][-len(d["P"]):]; F = b["F"][-len(d["P"]):]
    yrs = allm.sum() / 8766.0
    out["laws"][b["lab"]] = dict(structure=st.describe(), params=int(net.n_params),
                                 rain_share=[round(float(x), 4) for x in net.rain_b(b["fin"]["theta"])[0]],
                                 annual_mm={e.label(): round(float(F[allm, j].sum() / yrs), 1) for j, e in enumerate(st.edges)},
                                 stores={})
    for i in range(st.n_res):
        sv = S[allm, i]; lo, p90, hi = np.percentile(sv, [0.5, 90, 99.5])
        s = np.geomspace(0.3, max(hi * 1.3, 1.0), 400)
        q = np.zeros_like(s)
        for j, e in enumerate(st.edges):
            if e.src == i and e.kind == OUT:
                q += edge_flux(th[j], e.kind, s, np.ones_like(s), cfg)[0]
        if not q.any():
            continue
        inside = (s >= lo) & (s <= hi)
        ax.loglog(s, q, color=STYLE[i], lw=0.8, ls=":")
        ax.loglog(s[inside], q[inside], color=STYLE[i], lw=1.8, label=f"$S_{i}$")
        qa, qb = np.interp([p90, hi], s, q)
        out["laws"][b["lab"]]["stores"][f"S{i}"] = dict(
            S_p05=round(float(lo), 1), S_p90=round(float(p90), 1), S_p995=round(float(hi), 1),
            T_p90_h=round(float(p90 / qa), 1) if qa > 0 else None,
            exponent_p90_p995=round(float(np.log(qb / qa) / np.log(hi / p90)), 2) if hi > p90 and qa > 0 else None)
    ax.set_ylim(1e-5, 30)
    ax.set_xlabel("storage $S_i$ (mm)")
    if c == 0:
        ax.set_ylabel("outflow to the stream (mm h$^{-1}$)")
    ax.set_title(b["lab"], loc="left")
    ax.legend(loc="upper left")
    letter(ax, "abc"[c], x=-0.18)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "storage_discharge.pdf")); plt.close(fig)

# ------------------------------------------------------------------ Fig. 2: synthetic watershed
syn = load_results(os.path.join(H, "results/synthetic_sub4"))
js = json.load(open(os.path.join(H, "results/synthetic_sub4/results.json")))
sdata = make_dataset()
scfg = Config(scheme="implicit", substeps=js["args"].get("substeps", 1))
fin = syn["final"]
_, Qs, Ss, Fs = evaluate(fin["structure"], scfg, sdata, fin["theta"])
Ss = np.asarray(Ss)
fig = plt.figure(figsize=(7.2, 3.0))
gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1, 1], wspace=0.45, hspace=0.75)
ax = fig.add_subplot(gs[:, 0])
hist = js["history"]
path = [hist[0]["metrics"]["val"]["nse"]]
for h in hist[1:]:
    for cnd in h["candidates"]:
        ax.plot(h["step"], cnd["metrics"]["val"]["nse"], "o", ms=3.5, mfc="white", mec="#8C8C8C", mew=0.8, zorder=2)
    if h["accepted"]:
        path.append(max(cnd["metrics"]["val"]["nse"] for cnd in h["candidates"]))
ax.plot(range(len(path)), path, "-o", color=BLUE, ms=4.5, lw=1.4, zorder=3, label="accepted path")
ax.plot(len(path) - 1, path[-1], "*", color=ORANGE, ms=11, zorder=4, label="selected")
ax.plot([], [], "o", ms=3.5, mfc="white", mec="#8C8C8C", ls="none", label="candidate")
ax.axhline(js["noise_ceiling"]["val"], color="#555555", ls=":", lw=0.8)
ax.text(0.03, js["noise_ceiling"]["val"] + 0.001, "true Q against noisy data", fontsize=7, va="bottom", color="#555555",
        transform=ax.get_yaxis_transform())
ax.set_xticks(range(len(hist))); ax.set_xlabel("growth step"); ax.set_ylabel("validation NSE")
ax.set_xlim(-0.3, len(hist) - 0.6); ax.legend(loc="lower right")
ax.set_ylim(None, js["noise_ceiling"]["val"] + 0.006)
letter(ax, "a", x=-0.28, y=1.02)
edges = fin["structure"].edges
th = np.asarray(fin["theta"])[:len(edges) * 3 * scfg.H].reshape(len(edges), -1)
Strue = sdata["S"][1:]
for j, e in enumerate(edges):
    axj = fig.add_subplot(gs[j // 2, 1 + j % 2])
    lab = e.label()
    hi = np.percentile(Ss[:, e.src], 99.5)
    s = np.linspace(0, hi * 1.15, 200)
    axj.plot(s, edge_flux(th[j], e.kind, s, np.ones_like(s), scfg)[0], color=BLUE, lw=1.5, label="learned")
    if lab in TRUE_LAWS:
        tr = TRUE_LAWS[lab]
        axj.plot(s, tr(s, 1.0) if lab.startswith("ET") else tr(s), color=K, lw=0.9, ls="--", label="true")
        tlo, thi = np.percentile(Strue[:, e.src], [0.5, 99.5])
        axj.axvspan(tlo, thi, color="#CCCCCC", alpha=0.4, lw=0)
        off = Strue[365:, e.src].mean() - Ss[365:, e.src].mean()
        if abs(off) > 5:      # storage of a reservoir that never empties is identifiable only up to a constant
            ss = np.linspace(max(0, -off), hi * 1.15, 200)
            axj.plot(ss + off, edge_flux(th[j], e.kind, ss, np.ones_like(ss), scfg)[0], color=BLUE, lw=1.0, ls=":",
                     label=f"learned, shifted {off:+.0f} mm")
            axj.legend(loc="upper left", fontsize=6.5)
    name = {"ET(R0)": "ET from $S_0$ (per unit PET)", "R0->outlet": "quickflow from $S_0$",
            "R0->R1": "percolation $S_0\\to S_1$", "R1->outlet": "baseflow from $S_1$"}.get(lab, lab)
    axj.set_title(name, loc="left", fontsize=7.5)
    axj.set_xlabel(f"$S_{e.src}$ (mm)")
    axj.set_ylabel("ET/PET" if lab.startswith("ET") else "flux (mm d$^{-1}$)")
    if j == 0:
        axj.legend(loc="lower right")
        letter(axj, "b", x=-0.42, y=1.08)
fig.savefig(os.path.join(FIG, "synthetic.pdf"), bbox_inches="tight"); plt.close(fig)

print(json.dumps(out, indent=1))
