"""Stronger test of whether more complexity helps on Sligo Creek, beyond the
warm-started greedy step: (a) the step-4 structures from cold random starts,
(b) the selected structure with wider flux networks (H = 8 and 16).
usage: python3 check_complexity.py RESULTS_DIR DATA.npz"""
import json, os, pickle, sys, time
from multiprocessing import Pool
import numpy as np

from resnet.model import ReservoirNet, Config
from resnet.growth import expansions, evaluate, _job
from sligo_dataset import load_sligo

R, D = sys.argv[1:3]
res = pickle.load(open(os.path.join(R, "results.pkl"), "rb"))
a = json.load(open(os.path.join(R, "results.json")))["args"]
data = load_sligo(D)
final = res["final"]; st = final["structure"]
base = dict(scheme="implicit", substeps=a["substeps"], s_ref=a["s_ref"], q_ref=a["q_ref"], objective=a.get("objective", "nse"))
STARTS = 8
rng = np.random.default_rng(123)
jobs, tags = [], []
for tag, cst in expansions(st):
    if cst.n_res > a["max_res"] + 1:
        continue
    cfg = Config(**base)
    m = ReservoirNet(cst, cfg)
    for _ in range(STARTS):
        jobs.append((cst, cfg, data, m.init_params(rng), a["maxiter"])); tags.append((f"cold: {tag}", cfg))
for H in (8, 16):
    cfg = Config(H=H, **base)
    m = ReservoirNet(st, cfg)
    for _ in range(STARTS):
        jobs.append((st, cfg, data, m.init_params(rng), a["maxiter"])); tags.append((f"selected structure, H={H}", cfg))
t0 = time.time()
with Pool(min(32, os.cpu_count())) as pool:
    out = pool.map(_job, jobs)
best = {}
for (tag, cfg), (job, (th, L, nit)) in zip(tags, zip(jobs, out)):
    if tag not in best or L < best[tag][2]:
        best[tag] = (job[0], cfg, L, th)
rows = []
for tag, (cst, cfg, L, th) in best.items():
    ev = evaluate(cst, cfg, data, th)[0]
    n = ReservoirNet(cst, cfg).n_params
    rows.append(dict(tag=tag, n_params=n, train_loss=L, train_nse=ev["train"]["nse"], val_nse=ev["val"]["nse"], test_nse=ev["test"]["nse"],
                 train_lognse=ev["train"]["lognse"], val_lognse=ev["val"]["lognse"], test_lognse=ev["test"]["lognse"]))
    print(f"{tag:55s} p={n:4d} logNSE train {ev['train']['lognse']:.4f} val {ev['val']['lognse']:.4f} test {ev['test']['lognse']:.4f} | NSE val {ev['val']['nse']:.4f} test {ev['test']['nse']:.4f}", flush=True)
fm = final["metrics"]
ref = dict(tag="selected (reference)", n_params=ReservoirNet(st, Config(**base)).n_params,
           train_nse=fm["train"]["nse"], val_nse=fm["val"]["nse"], test_nse=fm["test"]["nse"],
           train_lognse=fm["train"].get("lognse"), val_lognse=fm["val"].get("lognse"), test_lognse=fm["test"].get("lognse"))
json.dump(dict(reference=ref, rows=rows, starts=STARTS, runtime_s=time.time() - t0),
          open(os.path.join(R, "complexity_check.json"), "w"), indent=1)
print("done", time.time() - t0)
