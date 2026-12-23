"""Synthetic experiment: grow a reservoir network from one reservoir and stop
when validation skill stops improving; then check flux recovery and compare
implicit vs explicit time stepping.

usage: python3 run_synthetic.py OUTDIR [--maxiter N] [--starts K]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from resnet.model import ReservoirNet, Structure, Edge, Config, OUT, INT, ET, nse
from resnet.synthetic import make_dataset
from resnet.growth import base_structure, expansions, warm_start, evaluate, _job
from resnet.store import save_results

ap = argparse.ArgumentParser()
ap.add_argument("outdir")
ap.add_argument("--maxiter", type=int, default=1500)
ap.add_argument("--starts", type=int, default=4)
ap.add_argument("--delta", type=float, default=0.005, help="min validation NSE gain to accept a growth step")
ap.add_argument("--max-res", type=int, default=4)
ap.add_argument("--back-edges", action="store_true", help="growth move (d): add a backward edge to an existing internal edge (two-way exchange)")
ap.add_argument("--two-way-links", action="store_true", help="growth move (e): add a two-way link Ri<->Rj between two unconnected reservoirs")
ap.add_argument("--rise", type=float, default=0.0, help="synthetic case only: capillary-rise rate of the true two-way exchange (0 = one-way truth)")
ap.add_argument("--substeps", type=int, default=1, help="model steps per day")
ap.add_argument("--data", default=None, help="real-data .npz (from sligo_data.py) instead of the synthetic case")
ap.add_argument("--s-ref", type=float, default=100.0)
ap.add_argument("--q-ref", type=float, default=1.0)
ap.add_argument("--objective", default="nse", choices=["nse", "lognse", "hybrid"], help="fit and select on NSE of Q, of log Q, or a weighted blend")
ap.add_argument("--log-weight", type=float, default=0.5, help="hybrid: weight on the log-Q term (0 = Q only, 1 = log Q only)")
ap.add_argument("--procs", type=int, default=32)
ap.add_argument("--seed", type=int, default=42, help="random seed for the starting points of every fit")
ap.add_argument("--compare-explicit", action="store_true", help="also refit the selected structure with the explicit scheme (reference only; the model always runs implicitly)")
args = ap.parse_args()
os.makedirs(args.outdir, exist_ok=True)

if args.data:
    from sligo_dataset import load_sligo
    data = load_sligo(args.data)
else:
    data = make_dataset(rise=args.rise)
cfg = Config(scheme="implicit", substeps=args.substeps, s_ref=args.s_ref, q_ref=args.q_ref, objective=args.objective, log_weight=args.log_weight)
KEY = args.objective
pool = Pool(min(args.procs, os.cpu_count()))
log = []


def fit_many(jobs):
    """jobs: list of (tag, structure, theta0). Returns best fit (by TRAIN loss) per tag."""
    res = pool.map(_job, [(st, cfg, data, th0, args.maxiter) for _, st, th0 in jobs])
    best = {}
    for (tag, st, _), (th, L, nit) in zip(jobs, res):
        if tag not in best or L < best[tag][2]:
            best[tag] = (st, th, L, nit)
    return best


t0 = time.time()
rng = np.random.default_rng(args.seed)
st0 = base_structure()
m0 = ReservoirNet(st0, cfg)
best = fit_many([("M1", st0, m0.init_params(rng)) for _ in range(args.starts)])
st, th, L, nit = best["M1"]
ev = evaluate(st, cfg, data, th)[0]
current = dict(name="M1: " + st.describe(), structure=st, theta=th, train_loss=L, metrics=ev)
history = [dict(step=0, chosen=current["name"], train_loss=L, metrics=ev, candidates=[])]
print(f"[{time.time()-t0:.0f}s] start {current['name']}  val NSE {ev['val']['nse']:.4f}  val logNSE {ev['val']['lognse']:.4f}", flush=True)
models = {"M1": current}

step = 0
while True:
    step += 1
    cands = [(tag, cst) for tag, cst in expansions(current["structure"], back_edges=args.back_edges, two_way_links=args.two_way_links) if cst.n_res <= args.max_res]
    if not cands:
        break
    jobs = []
    for tag, cst in cands:
        for k in range(args.starts):
            jobs.append((tag, cst, warm_start(current["structure"], current["theta"], cst, cfg, rng)))
    fits = fit_many(jobs)
    cand_rows = []
    for tag, (cst, cth, cL, cnit) in fits.items():
        cev = evaluate(cst, cfg, data, cth)[0]
        cand_rows.append(dict(tag=tag, structure=cst.describe(), train_loss=cL, metrics=cev,
                              _st=cst, _th=cth))
        print(f"   candidate {tag:28s} train loss {cL:.5f}  val NSE {cev['val']['nse']:.4f}  val logNSE {cev['val']['lognse']:.4f}  test NSE {cev['test']['nse']:.4f}  test logNSE {cev['test']['lognse']:.4f}", flush=True)
    win = max(cand_rows, key=lambda r: r["metrics"]["val"][KEY])
    gain = win["metrics"]["val"][KEY] - current["metrics"]["val"][KEY]
    accepted = bool(gain >= args.delta)
    history.append(dict(step=step, parent=current["name"], best_candidate=win["tag"], val_gain=gain,
                        accepted=accepted,
                        candidates=[{k: v for k, v in r.items() if not k.startswith("_")} for r in cand_rows]))
    models[f"step{step}_best"] = dict(name=win["tag"], structure=win["_st"], theta=win["_th"],
                                      train_loss=win["train_loss"], metrics=win["metrics"])
    print(f"[{time.time()-t0:.0f}s] step {step}: best '{win['tag']}' val gain {gain:+.4f} -> "
          f"{'ACCEPT' if accepted else 'STOP'}", flush=True)
    if not accepted:
        break
    current = dict(name=f"M{step+1}: " + win["_st"].describe(), structure=win["_st"], theta=win["_th"],
                   train_loss=win["train_loss"], metrics=win["metrics"])
    models[f"M{step+1}"] = current

final = current
print("FINAL:", final["name"], flush=True)

# ---- cold-start refit of the selected structure; the explicit refit is a reference only (--compare-explicit)
cmp = {}
for scheme in (["implicit", "explicit"] if args.compare_explicit else ["implicit"]):
    c2 = Config(scheme=scheme, substeps=args.substeps, s_ref=args.s_ref, q_ref=args.q_ref, objective=args.objective, log_weight=args.log_weight)
    mm = ReservoirNet(final["structure"], c2)
    r2 = np.random.default_rng(args.seed + 1000)
    res = pool.map(_job, [(final["structure"], c2, data, mm.init_params(r2), args.maxiter)
                          for _ in range(args.starts)])
    th_b, L_b, _ = min(res, key=lambda r: r[1])
    cmp[scheme] = dict(theta=th_b, train_loss=L_b, metrics=evaluate(final["structure"], c2, data, th_b)[0])
    print(scheme, "cold-start fit: test NSE", cmp[scheme]["metrics"]["test"]["nse"], flush=True)

pool.close()
save_results(args.outdir, dict(models=models, history=history, final=final, cmp=cmp, args=vars(args)))


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items() if not k.startswith("_") and k not in ("theta", "structure")}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


json.dump(clean(dict(history=history, final=final["name"], final_metrics=final["metrics"],
                     scheme_comparison={k: dict(train_loss=v["train_loss"], metrics=v["metrics"]) for k, v in cmp.items()},
                     noise_ceiling=({p: nse(data["Q"][m], data["Qobs"][m]) for p, m in data["masks"].items() if p != "spinup"} if not args.data else None),
                     runtime_s=time.time() - t0, args=vars(args))),
          open(os.path.join(args.outdir, "results.json"), "w"), indent=1)
print(f"done in {time.time()-t0:.0f}s")
