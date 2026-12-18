"""Synthetic example for the preprint: fit the known two-storage structure, with a two-way
exchange between soil and groundwater (percolation down, capillary rise up), (no structure
search) with the blended Q / log-Q objective at three weights, and check how well the
learned flux laws, internal fluxes and storages match the known truth.

usage (from this folder):
    OMP_NUM_THREADS=1 python3 synthetic_example.py ../results [--starts 8] [--substeps 4]

Uses the model code in code/resnet at the repository root (implicit scheme only).
"""
import argparse, json, os, sys, time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "code"))

from resnet.model import ReservoirNet, Structure, Edge, Config, OUT, INT, ET, nse, edge_flux  # noqa: E402
from resnet.synthetic import make_dataset, true_laws  # noqa: E402
from resnet.growth import fit, evaluate, with_spinup  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("outdir")
ap.add_argument("--starts", type=int, default=8)
ap.add_argument("--substeps", type=int, default=4)
ap.add_argument("--maxiter", type=int, default=1500)
ap.add_argument("--weights", default="0,0.5,1")
ap.add_argument("--seed", type=int, default=7)
args = ap.parse_args()
os.makedirs(args.outdir, exist_ok=True)

RISE = 0.5   # capillary rise R1->R0 = RISE * tanh(S1 / 150) mm/d
TRUE_ST = Structure(2, (Edge(0, ET), Edge(0, OUT), Edge(0, INT, 1), Edge(1, OUT), Edge(1, INT, 0)))
TRUE_LAWS = true_laws(RISE)
data = make_dataset(rise=RISE)
weights = [float(w) for w in args.weights.split(",")]


def cfg_for(w):
    return Config(scheme="implicit", substeps=args.substeps, objective="hybrid", log_weight=w)


def job(a):
    w, th0 = a
    th, L, nit = fit(TRUE_ST, cfg_for(w), data, th0, args.maxiter)
    return w, th, L, nit


rng = np.random.default_rng(args.seed)
jobs = []
for w in weights:
    m = ReservoirNet(TRUE_ST, cfg_for(w))
    jobs += [(w, m.init_params(rng)) for _ in range(args.starts)]
t0 = time.time()
with Pool(min(len(jobs), os.cpu_count())) as pool:
    res = pool.map(job, jobs)
print(f"fits done in {time.time() - t0:.0f} s", flush=True)

# truth: noise ceiling and flux series
_, _, Qo_all, masks, k = with_spinup(data)
Qtrue = np.concatenate([np.zeros(k), data["Q"]])
ceiling = {p: dict(nse=nse(Qtrue[masks[p]], Qo_all[masks[p]]),
                   lognse=nse(np.log(Qtrue[masks[p]] + 0.01 * Qo_all[masks["train"]].mean()),
                              np.log(Qo_all[masks[p]] + 0.01 * Qo_all[masks["train"]].mean())))
           for p in ["train", "val", "test"]}
comp = data["comp"]  # ET, quick, perc, base, rise (daily means of truth)
true_series = {"ET(R0)": comp[:, 0], "R0->outlet": comp[:, 1], "R0->R1": comp[:, 2], "R1->outlet": comp[:, 3],
               "R1->R0": comp[:, 4]}

out = dict(args=vars(args), ceiling=ceiling, fits={})
for w in weights:
    rows = [r for r in res if r[0] == w]
    losses = sorted(r[2] for r in rows)
    w_, th, L, nit = min(rows, key=lambda r: r[2])     # best TRAINING loss; validation never used
    cfg = cfg_for(w)
    ev, Q, S, F = evaluate(TRUE_ST, cfg, data, th)
    # flux series recovery (whole record after spin-up)
    fs = {}
    for j, e in enumerate(TRUE_ST.edges):
        lab = e.label()
        fs[lab] = dict(nse=nse(F[:, j], true_series[lab]),
                       mean_learned=float(F[:, j].mean() * 365), mean_true=float(true_series[lab].mean() * 365))
    # net exchange S0 -> S1 (percolation minus capillary rise): can take either sign
    jp, jr = 2, 4
    net_l, net_t = F[:, jp] - F[:, jr], comp[:, 2] - comp[:, 4]
    fs["net exchange"] = dict(nse=nse(net_l, net_t), mean_learned=float(net_l.mean() * 365),
                              mean_true=float(net_t.mean() * 365), frac_up_true=float((net_t < 0).mean()),
                              frac_up_learned=float((net_l < 0).mean()))
    up_t, up_l = net_t < 0, net_l < 0   # day-by-day direction of the net exchange
    fs["net exchange"].update(up_days_true=int(up_t.sum()), up_days_learned=int(up_l.sum()),
                              up_days_correct=int((up_t & up_l).sum()))
    st = {}
    for i in range(2):
        st[f"S{i}"] = dict(r=float(np.corrcoef(S[:, i], data["S"][1:, i])[0, 1]),
                           mean_learned=float(S[:, i].mean()), mean_true=float(data["S"][1:, i].mean()))
    # learned law vs true law within the visited range (after shifting by the storage offset)
    laws = {}
    th_e = th.reshape(len(TRUE_ST.edges), -1)
    for j, e in enumerate(TRUE_ST.edges):
        lab = e.label()
        lo, hi = np.percentile(data["S"][1:, e.src], [0.5, 99.5])
        s_true = np.linspace(lo, hi, 200)
        off = st[f"S{e.src}"]["mean_learned"] - st[f"S{e.src}"]["mean_true"]
        s_l = np.maximum(s_true + off, 0.0)
        pet = np.ones_like(s_true)
        fl = edge_flux(th_e[j], e.kind, s_l, pet, cfg)[0]
        ft = TRUE_LAWS[lab](s_true) if e.kind != ET else TRUE_LAWS[lab](s_true, 1.0)
        laws[lab] = dict(rel_rmse_shifted=float(np.sqrt(np.mean((fl - ft) ** 2)) / (ft.max() - ft.min())),
                         offset_mm=float(off), range=[float(lo), float(hi)])
    out["fits"][str(w)] = dict(weight=w, theta=th.tolist(), train_loss=L, iterations=nit,
                               start_losses=losses, metrics=ev, flux_series=fs, storages=st, laws=laws)
    print(f"w={w}: val NSE {ev['val']['nse']:.4f} logNSE {ev['val']['lognse']:.4f} | "
          f"test NSE {ev['test']['nse']:.4f} logNSE {ev['test']['lognse']:.4f} | "
          + ", ".join(f"{k} {v['nse']:.3f}" for k, v in fs.items()), flush=True)

json.dump(out, open(os.path.join(args.outdir, "synthetic_example.json"), "w"), indent=1)
