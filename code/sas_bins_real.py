"""Re-scores fits of run_sas_real.py with other numbers of daily age bins K, parameters unchanged.
usage (repository root): python3 code/sas_bins_real.py OUT.json RUNDIR:TAG[,...] --K 366,731,1600,3653 [--procs 6]
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resnet.model import ReservoirNet, Structure, Edge, Config, INT, ET
from resnet.store import load_results
from sligo_dataset import load_sligo
from sas.ages import AgeModel, LEARNED, POWER, GAMMA, UNIFORM, nse
KIND = dict(learned=LEARNED, powerlaw=POWER, gamma=GAMMA, uniform=UNIFORM)


def run(job):
    d, tag, K = job
    r = json.load(open(f"{d}/results.json")); a = r["args"]; f = next(x for x in r["fits"] if x["tag"] == tag)
    z = np.load(f"{d}/predictions.npz"); CP, Co = z["CP"].copy(), z["Cobs"]; TR = a["tracers"].split(",")
    data = load_sligo(a["data"]); t = data["time"].astype("datetime64[D]")
    fm = load_results(a["flow"]); g = fm["args"]; fm = fm["final"]; st0 = fm["structure"]
    net = ReservoirNet(st0, Config(scheme="implicit", substeps=g["substeps"], s_ref=g["s_ref"], q_ref=g["q_ref"], objective=g["objective"]))
    _, S0, F = net.predict(fm["theta"], data["P"], data["PET"]); b0, _ = net.rain_b(fm["theta"])
    order = r["reservoir_order"]; new = {o: k for k, o in enumerate(order)}
    st = Structure(st0.n_res, tuple(Edge(new[e.src], e.kind, new[e.dst] if e.kind == INT else e.dst) for e in st0.edges), tuple(new[i] for i in st0.rain_to))
    kap = np.ones((len(st.edges), len(TR)))
    for j, e in enumerate(st.edges):
        if e.kind == ET: kap[j, TR.index("Cl")] = f["kappa_et"]
    am = AgeModel(st, [KIND[tag.split("_")[0]]] * len(st.edges), kap, K=K, H=a["H"])
    CP[:, TR.index("Cl")] *= f["input_factor"]
    c0 = np.repeat(np.array(r["c0"])[:, None], st.n_res, axis=1); t0 = time.time()
    C = am.forward(np.array(f["params"][:am.n_params]), data["P"], b0[order], S0[:, order], F, CP, c0, W0=np.array(f["W0"]))["C"]
    C[:, TR.index("d18O")] += f["offset"]
    if a.get("tracer_periods"): per = {k: v.split(":") for k, v in (p.split("=") for p in a["tracer_periods"].split(","))}
    else: s = a["tracer_split"].split(","); per = dict(train=s[:2], val=s[1:3], test=s[2:4])
    sk = {p: {x: float(nse(C[(t >= np.datetime64(u)) & (t < np.datetime64(v)), j], Co[(t >= np.datetime64(u)) & (t < np.datetime64(v)), j])) for j, x in enumerate(TR)} for p, (u, v) in per.items()}
    return dict(run=d, tag=tag, K=K, loss=sum(1 - v for v in sk["train"].values()), saved_loss=f["train_loss"], skill=sk, seconds=time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("fits"); ap.add_argument("--K", default="366,731,1600,3653"); ap.add_argument("--procs", type=int, default=6)
    A = ap.parse_args()
    jobs = [(*x.split(":"), int(k)) for x in A.fits.split(",") for k in A.K.split(",")]
    with Pool(A.procs) as p:
        res = []
        for q in p.imap(run, jobs, chunksize=1):
            res.append(q); print(q["run"].split("/")[-1], q["tag"], "K", q["K"], "loss %.4f (saved %.4f)" % (q["loss"], q["saved_loss"]), {p_: [round(v, 3) for v in s.values()] for p_, s in q["skill"].items()}, "%.0fs" % q["seconds"], flush=True)
    json.dump(res, open(A.out, "w"), indent=1)
