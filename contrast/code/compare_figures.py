"""Figures and a summary table comparing the selected reservoir networks of several basins.

usage: python3 compare_figures.py OUTDIR LABEL:RESULTS_DIR:DATA.npz [LABEL:RESULTS_DIR:DATA.npz ...]
"""
import json, os, pickle, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "code"))
from resnet.model import ReservoirNet, Config, edge_flux, OUT, INT, LOSS, ET  # noqa: E402
from resnet.growth import evaluate  # noqa: E402
from sligo_dataset import load_sligo  # noqa: E402

OUTD = sys.argv[1]; os.makedirs(OUTD, exist_ok=True)
specs = [s.split(":", 2) for s in sys.argv[2:]]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
COL = ["#00798c", "#d1495b", "#edae49", "#30638e", "#6a4c93"]
PER = [("train", "Cal 2015–16"), ("val", "Val 2017"), ("test", "Test 2018")]

B = []
for lab, R, D in specs:
    res = pickle.load(open(os.path.join(R, "results.pkl"), "rb"))
    a = res["args"]
    data = load_sligo(D)
    cfg = Config(scheme="implicit", substeps=a["substeps"], s_ref=a["s_ref"], q_ref=a["q_ref"],
                 objective=a.get("objective", "nse"))
    fin, m1 = res["final"], res["models"]["M1"]
    met, Q, S, F = evaluate(fin["structure"], cfg, data, fin["theta"])
    met1, Q1, _, _ = evaluate(m1["structure"], cfg, data, m1["theta"])
    B.append(dict(lab=lab, res=res, a=a, data=data, cfg=cfg, fin=fin, met=met, met1=met1, Q=Q, S=S, F=F, Q1=Q1))

# ---------------- hydrographs: test year daily (log) + largest test event, one row per basin
fig, axs = plt.subplots(len(B), 2, figsize=(9.5, 2.6 * len(B)), gridspec_kw=dict(width_ratios=[2.2, 1]), squeeze=False)
for r, b in enumerate(B):
    t, d = b["data"]["time"], b["data"]
    allm = d["masks"]["train"] | d["masks"]["val"] | d["masks"]["test"]
    Qo = np.where(allm, d["Qobs"], np.nan)
    idx = np.where((t >= np.datetime64("2018-01-01")) & (t < np.datetime64("2019-01-01")))[0]
    nd = len(idx) // 24
    dm = lambda x: np.nanmean(x[idx[:nd * 24]].reshape(nd, 24), 1)
    ax = axs[r, 0]
    ax.plot(np.arange(nd), dm(Qo), color="#222", lw=1.0, label="observed")
    ax.plot(np.arange(nd), dm(b["Q1"]), color="#d1495b", lw=0.7, label=f"one store (test NSE {b['met1']['test']['nse']:.2f})")
    ax.plot(np.arange(nd), dm(b["Q"]), color="#00798c", lw=0.9, ls="--",
            label=f"selected (test NSE {b['met']['test']['nse']:.2f}, logNSE {b['met']['test']['lognse']:.2f})")
    ax.set_yscale("log"); ax.set_ylabel("daily mean Q (mm/h)"); ax.set_title(b["lab"], loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=7); ax.set_xlabel("day of 2018 (test)")
    k = idx[np.nanargmax(Qo[idx])]
    w = slice(k - 48, k + 96); hrs = np.arange(-48, 96)
    ax = axs[r, 1]; ax2 = ax.twinx()
    ax2.bar(hrs, d["P"][w], color="#5b8bd6", width=1.0, alpha=0.5); ax2.invert_yaxis(); ax2.set_ylabel("P (mm/h)", fontsize=8)
    ax.plot(hrs, Qo[w], color="#222", lw=1.1); ax.plot(hrs, b["Q1"][w], color="#d1495b", lw=0.8)
    ax.plot(hrs, b["Q"][w], color="#00798c", lw=0.9, ls="--")
    ax.set_xlabel(f"h from peak {str(t[k])[:13]} UTC", fontsize=8); ax.set_ylabel("Q (mm/h)")
fig.tight_layout(); fig.savefig(os.path.join(OUTD, "hydrographs_test2018.png"), dpi=170); plt.close(fig)

# ---------------- all periods, daily, selected model
fig, axs = plt.subplots(len(B), 1, figsize=(9.5, 2.3 * len(B)), squeeze=False)
for r, b in enumerate(B):
    t, d = b["data"]["time"], b["data"]
    allm = d["masks"]["train"] | d["masks"]["val"] | d["masks"]["test"]
    ii = np.where(t >= np.datetime64("2015-01-01"))[0]; nd = len(ii) // 24
    dd = t[ii[:nd * 24]].reshape(nd, 24)[:, 0]
    qo = np.nanmean(np.where(allm, d["Qobs"], np.nan)[ii[:nd * 24]].reshape(nd, 24), 1)
    ax = axs[r, 0]
    ax.plot(dd, qo, color="#222", lw=0.7, label="observed")
    ax.plot(dd, b["Q"][ii[:nd * 24]].reshape(nd, 24).mean(1), color="#00798c", lw=0.7, ls="--", label="selected model")
    for y in ("2017-01-01", "2018-01-01"):
        ax.axvline(np.datetime64(y), color="#888", lw=0.6)
    ax.set_yscale("log"); ax.set_ylabel("Q (mm/h)")
    ax.set_title(b["lab"] + ":  " + ",  ".join(f"{pl} NSE {b['met'][k]['nse']:.2f} / logNSE {b['met'][k]['lognse']:.2f}" for k, pl in PER),
                 loc="left", fontsize=8.5)
    if r == 0: ax.legend(frameon=False, fontsize=7.5, ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(OUTD, "hydrographs_all_periods.png"), dpi=170); plt.close(fig)

# ---------------- learned laws: outlet discharge vs storage, and the sinks, per basin
summary = []
fig, axs = plt.subplots(1, 3, figsize=(10, 3.2))
for c, b in enumerate(B):
    st, cfg = b["fin"]["structure"], b["cfg"]
    mf = ReservoirNet(st, cfg); th = mf.split(b["fin"]["theta"]); share = mf.rain_b(b["fin"]["theta"])[0]
    d = b["data"]; allm = d["masks"]["train"] | d["masks"]["val"] | d["masks"]["test"]
    k = len(b["F"]) - len(d["P"])
    F = b["F"][-len(d["P"]):] if k > 0 else b["F"]
    S = b["S"][-len(d["P"]):]
    ann = {e.label(): 8760 * float(F[allm, j].mean()) for j, e in enumerate(st.edges)}
    row = dict(basin=b["lab"], structure=st.describe(), rain_share=[round(float(x), 3) for x in share],
               annual_mm=ann, P_mm=8760 * float(d["P"][allm].mean()), Qobs_mm=8760 * float(d["Qobs"][allm].mean()),
               PET_mm=8760 * float(d["PET"][allm].mean()), stores=[])
    for i in range(st.n_res):
        s_vis = S[allm, i]; lo, med, hi = np.percentile(s_vis, [1, 90, 99.5])
        s = np.linspace(0, hi * 1.05, 300)
        qout = np.zeros_like(s); qint = np.zeros_like(s); qloss = np.zeros_like(s)
        for j, e in enumerate(st.edges):
            if e.src != i: continue
            f = edge_flux(th[j], e.kind, s, np.ones_like(s), cfg)[0]
            if e.kind == OUT: qout += f
            elif e.kind == INT: qint += f
            elif e.kind == LOSS: qloss += f
        info = dict(store=i, S_p1=float(lo), S_p90=float(med), S_p995=float(hi))
        if qout.any():
            qm = np.interp(med, s, qout); qh = np.interp(hi, s, qout)
            dq = np.gradient(qout, s)
            info.update(Qout_at_p90=float(qm), Qout_at_p995=float(qh),
                        T_res_p90_h=float(med / qm) if qm > 0 else None,
                        dQdS_p90_per_h=float(np.interp(med, s, dq)),
                        exponent_b=float(np.log(max(qh, 1e-12) / max(qm, 1e-12)) / np.log(hi / med)) if hi > med > 0 else None)
            ls = "-" if i == 0 else ("--" if i == 1 else ":")
            axs[0].plot(s, qout, color=COL[c], ls=ls, lw=1.4, label=f"{b['lab']} S{i}")
            axs[0].plot([med], [qm], "o", color=COL[c], ms=3)
            axs[1].loglog(s[1:], qout[1:], color=COL[c], ls=ls, lw=1.4)
        if qloss.any():
            axs[2].plot(s, qloss, color=COL[c], ls="-" if i == 0 else "--", lw=1.4, label=f"{b['lab']} loss S{i}")
        row["stores"].append(info)
    summary.append(row)
axs[0].set_xlabel("storage (mm)"); axs[0].set_ylabel("outflow to stream (mm/h)"); axs[0].set_title("storage–discharge (linear)", fontsize=9)
axs[0].legend(frameon=False, fontsize=6.5)
axs[1].set_xlabel("storage (mm)"); axs[1].set_ylabel("outflow (mm/h)"); axs[1].set_title("storage–discharge (log–log)", fontsize=9)
axs[2].set_xlabel("storage (mm)"); axs[2].set_ylabel("deep loss (mm/h)"); axs[2].set_title("deep loss", fontsize=9)
axs[2].legend(frameon=False, fontsize=6.5)
fig.tight_layout(); fig.savefig(os.path.join(OUTD, "storage_discharge.png"), dpi=170); plt.close(fig)

# ---------------- storages over time
fig, axs = plt.subplots(len(B), 1, figsize=(9.5, 2.0 * len(B)), squeeze=False)
for r, b in enumerate(B):
    t = b["data"]["time"]; S = b["S"][-len(t):]; sel = t >= np.datetime64("2015-01-01")
    for i in range(S.shape[1]):
        axs[r, 0].plot(t[sel], S[sel, i], lw=0.6, label=f"S{i}")
    axs[r, 0].set_yscale("symlog", linthresh=1); axs[r, 0].set_ylabel("S (mm)"); axs[r, 0].set_title(b["lab"], loc="left", fontsize=9)
    axs[r, 0].legend(frameon=False, fontsize=7, ncol=4)
fig.tight_layout(); fig.savefig(os.path.join(OUTD, "storages.png"), dpi=170); plt.close(fig)

# ---------------- table
tab = []
for b, row in zip(B, summary):
    hist = b["res"]["history"]
    path = [h["chosen"] for h in hist[:1]] + [f"step {h['step']}: {h['best_candidate']} ({h['val_gain']:+.3f}, {'accept' if h['accepted'] else 'stop'})" for h in hist[1:]]
    tab.append(dict(row, growth=path, metrics={k: {m: b["met"][k][m] for m in ("nse", "lognse", "kge", "pbias", "rmse")} for k, _ in PER},
                    m1_metrics={k: {m: b["met1"][k][m] for m in ("nse", "lognse", "kge", "pbias")} for k, _ in PER},
                    scheme=b["res"]["cmp"] and {k: {m: v["metrics"]["test"].get(m) for m in ("nse", "lognse")} for k, v in b["res"]["cmp"].items()},
                    n_params=int(ReservoirNet(b["fin"]["structure"], b["cfg"]).n_params)))
json.dump(tab, open(os.path.join(OUTD, "comparison.json"), "w"), indent=1, default=float)
print(json.dumps(tab, indent=1, default=float))
