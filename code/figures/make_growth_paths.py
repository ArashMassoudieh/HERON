"""Figure growth_paths.pdf: validation log-NSE of every growth candidate against its parameter count.

Usage: python3 code/figures/make_growth_paths.py [SLIGO.json CATTAIL.json LITTLE.json OUT.pdf [LITTLE_SELECTED.json]]
With no arguments (run from the repository root) it draws figures/growth_paths.pdf of the AWR paper.
(results.json of the growth runs, e.g. ../results/twoway/sligo_w1, usgs01591400_w1, usgs11481200_w1). If
LITTLE_SELECTED.json is given, the accepted path of that run is drawn dashed in panel c and its end is marked as
the selected model instead of the end of the LITTLE.json path.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = 4  # hidden units per flux network -> 3H = 12 parameters per flux


def added_params(tag):
    if "fast store" in tag:
        return 3 * H + 1          # one outlet flux + one rain-share logit
    if "fed by" in tag:
        return 2 * 3 * H          # feed flux + outlet flux
    if "deep loss" in tag or "back edge" in tag:
        return 3 * H              # one flux
    if "two-way link" in tag:
        return 2 * 3 * H          # two fluxes
    raise ValueError(tag)


names = ["Sligo Creek (urban)", "Cattail Creek (rural)", "Little River (forested)"]
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
def path(h, ax=None):
    pts = [(2 * 3 * H, h[0]["metrics"]["val"]["lognse"])]   # M1: ET + outlet flux
    for st in h[1:]:
        cur = pts[-1][0]
        if ax is not None:
            for c in st["candidates"]:
                ax.plot(cur + added_params(c["tag"]), c["metrics"]["val"]["lognse"], "o", ms=3.5,
                        mfc="white", mec="#8C8C8C", mew=0.8, zorder=2)
        if st["accepted"]:
            w = max(st["candidates"], key=lambda c: c["metrics"]["val"]["lognse"])
            pts.append((cur + added_params(w["tag"]), w["metrics"]["val"]["lognse"]))
    return zip(*pts)


if len(sys.argv) == 1:     # defaults: the runs behind the AWR paper, from the repository root
    sys.argv += ["results/twoway/sligo_w1/results.json", "results/twoway/usgs01591400_w1/results.json",
                 "results/twoway/usgs11481200_w1/results.json", "figures/growth_paths.pdf",
                 "contrast/results/usgs11481200/results.json"]
extra = sys.argv[5] if len(sys.argv) > 5 else None
for k, (ax, name, fn) in enumerate(zip(axs, names, sys.argv[1:4])):
    p, v = path(json.load(open(fn))["history"], ax)
    ax.plot(p, v, "-o", color="#1F5F8B", ms=4.5, lw=1.4, zorder=3)
    if k == 2 and extra:
        p, v = path(json.load(open(extra))["history"])
        ax.plot(p, v, "--", color="#D17A00", lw=1.1, zorder=3)
    ax.plot(p[-1], v[-1], "*", color="#D17A00", ms=11, zorder=4)
    ax.set_title(name, loc="left")
    ax.set_xlabel("Trainable parameters")
    if k == 0:
        ax.set_ylabel("Validation log-NSE (2017)")
    ax.margins(0.07)
    ax.text(-0.18, 1.02, "abc"[k], transform=ax.transAxes, fontweight="bold", fontsize=10)
axs[0].plot([], [], "o", ms=3.5, mfc="white", mec="#8C8C8C", ls="none", label="candidate")
axs[0].plot([], [], "-o", color="#1F5F8B", ms=4.5, label="accepted path")
axs[0].plot([], [], "*", color="#D17A00", ms=9, ls="none", label="selected")
axs[0].legend(loc="lower right")
if extra:
    axs[2].plot([], [], "--", color="#D17A00", lw=1.1, label="path with moves (a)-(c)")
    axs[2].legend(loc="lower right")
fig.tight_layout()
fig.savefig(sys.argv[4], bbox_inches="tight")
