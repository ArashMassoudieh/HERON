"""Controlled structure x weight comparison: refit each selected structure at each weight w
(weight on the log-Q term) from cold random starts.
usage: python3 structure_weight.py DATA.npz OUT.json NAME:RESULTS_DIR [...]  [--weights 0,0.3,0.7,1] [--starts 8]"""
import argparse, json, os, time
from multiprocessing import Pool
import numpy as np
from resnet.model import ReservoirNet, Config
from resnet.store import load_results
from resnet.growth import evaluate, _job
from sligo_dataset import load_sligo

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("out"); ap.add_argument("runs", nargs="+")
ap.add_argument("--weights", default="0,0.3,0.7,1"); ap.add_argument("--starts", type=int, default=8)
ap.add_argument("--maxiter", type=int, default=1500)
args = ap.parse_args()
data = load_sligo(args.data)
W = [float(x) for x in args.weights.split(",")]
structs = []
for spec in args.runs:
    name, R = spec.split(":", 1)
    res = load_results(R)
    a = json.load(open(os.path.join(R, "results.json")))["args"]
    structs.append((name, res["final"]["structure"], a))
rng = np.random.default_rng(2026)
jobs, keys = [], []
for name, st, a in structs:
    for w in W:
        cfg = Config(scheme="implicit", substeps=a["substeps"], s_ref=a["s_ref"], q_ref=a["q_ref"], objective="hybrid", log_weight=w)
        m = ReservoirNet(st, cfg)
        for s in range(args.starts):
            jobs.append((st, cfg, data, m.init_params(rng), args.maxiter)); keys.append((name, w, cfg))
t0 = time.time()
with Pool(min(32, os.cpu_count())) as pool:
    out = pool.map(_job, jobs, chunksize=1)
rows = []
for (name, w, cfg), job, (th, L, nit) in zip(keys, jobs, out):
    ev = evaluate(job[0], cfg, data, th)[0]
    rows.append(dict(structure=name, w=w, n_params=ReservoirNet(job[0], cfg).n_params, train_loss=L,
                     **{f"{k}_{x}": ev[k][x] for k in ["train", "val", "test"] for x in ["nse", "lognse", "kge", "pbias"]}))
json.dump(dict(rows=rows, starts=args.starts, runtime_s=time.time() - t0,
               structures={n: st.describe() for n, st, _ in structs}), open(args.out, "w"), indent=1)
for name, _, _ in structs:
    for w in W:
        rr = [r for r in rows if r["structure"] == name and r["w"] == w]
        b = min(rr, key=lambda r: r["train_loss"])
        tn = [r["test_nse"] for r in rr]; tl = [r["test_lognse"] for r in rr]
        print(f"{name:10s} w={w:<4g} best-train: val NSE {b['val_nse']:.3f} logNSE {b['val_lognse']:.3f} | test NSE {b['test_nse']:.3f} "
              f"logNSE {b['test_lognse']:.3f}  [test NSE range {min(tn):.2f}-{max(tn):.2f}, logNSE {min(tl):.2f}-{max(tl):.2f}]", flush=True)
print("done", time.time() - t0)
