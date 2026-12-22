"""Water ages of the stream for fits made by run_sas_real.py.

Runs the ages once more from the start of the record with daily bins as long as the record, so
that only water older than the record is lumped, and forms the outlet age distribution
p_Q(T, t) = sum_e F_e dOmega_e(T, t) / sum_e F_e over the outlet fluxes. Water still in the initial
(lumped) store counts as its minimum age, so the mean transit time is a lower bound; its share
of the discharge is reported as 'lumped'.

Per fit, on the flow-weighted age distribution of the test period: mean transit time (d), median age (d),
young-water fraction (< 90 d). Summary: the best-validation start and the range over all starts of
the same family whose mean validation NSE is within 0.05 of it.

usage: python3 sas_ages_real.py OUT.json RUNDIR [...] [--procs 6]
"""
import argparse, json, os, sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resnet.model import ReservoirNet, Structure, Edge, Config, INT, OUT
from resnet.store import load_results
from sligo_dataset import load_sligo
from sas.ages import AgeModel, LEARNED, POWER, GAMMA, UNIFORM

KIND = dict(learned=LEARNED, powerlaw=POWER, gamma=GAMMA, uniform=UNIFORM)


def test_mask(a, t):
    if a.get("tracer_periods"):
        s = dict(p.split("=") for p in a["tracer_periods"].split(","))["test"].split(":")
    else:
        s = a["tracer_split"].split(",")[2:4]
    return (t >= np.datetime64(s[0])) & (t < np.datetime64(s[1]))


def ages(job):
    run, tag = job
    r = json.load(open(f"{run}/results.json")); a = r["args"]
    f = next(x for x in r["fits"] if x["tag"] == tag)
    data = load_sligo(a["data"])
    fm = load_results(a["flow"]); g = fm["args"]; fm = fm["final"]
    st0 = fm["structure"]
    net = ReservoirNet(st0, Config(scheme="implicit", substeps=g["substeps"], s_ref=g["s_ref"], q_ref=g["q_ref"], objective=g["objective"]))
    _, S0, F = net.predict(fm["theta"], data["P"], data["PET"])
    b0, _ = net.rain_b(fm["theta"])
    order = r["reservoir_order"]; new = {o: k for k, o in enumerate(order)}
    st = Structure(st0.n_res, tuple(Edge(new[e.src], e.kind, new[e.dst] if e.kind == INT else e.dst) for e in st0.edges), tuple(new[i] for i in st0.rain_to))
    T, N, E = len(data["P"]), st.n_res, len(st.edges)
    am = AgeModel(st, [KIND[tag.split("_")[0]]] * E, np.ones((E, 1)), K=T, h=1.0, H=a["H"])
    par = np.array(f["params"][:am.n_params])
    S = S0[:, order] + np.array(f["W0"])[None, :]
    s = am.forward(par, data["P"], b0[order], S, F, np.zeros((T, 1)), np.zeros((1, N)), store=True)["s"]
    m = np.flatnonzero(test_mask(a, data["time"].astype("datetime64[D]")))
    cdf, tot, day_med = np.zeros(T), 0.0, []
    for n in m:
        c = sum(F[n, j] * am.omega(par, j, np.clip(s[n + 1, e.src] / S[n + 1, e.src], 0, 1)) for j, e in enumerate(st.edges) if e.kind == OUT)
        q = sum(F[n, j] for j, e in enumerate(st.edges) if e.kind == OUT)
        cdf += c; tot += q
    cdf /= tot
    p = np.diff(np.r_[0, cdf]); age = np.arange(T) + 0.5
    return dict(run=os.path.basename(run.rstrip("/")), tag=tag, val=float(np.mean(list(f["skill"]["val"].values()))), mtt_d=float(p @ age),
                median_d=float(np.interp(0.5, cdf, np.arange(1, T + 1))), fyw90=float(np.interp(90, np.arange(1, T + 1), cdf)),
                lumped=float(p[-1]), cdf_check=float(cdf[-1]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("runs", nargs="+"); ap.add_argument("--procs", type=int, default=6)
    A = ap.parse_args()
    jobs = []
    for run in A.runs:
        fits = [f for f in json.load(open(f"{run}/results.json"))["fits"] if "_W0" in f["tag"]]
        v = {f["tag"]: np.mean(list(f["skill"]["val"].values())) for f in fits}
        for fam in {t.split("_")[0] for t in v}:
            b = max(x for t, x in v.items() if t.startswith(fam))
            jobs += [(run, t) for t, x in v.items() if t.startswith(fam) and x >= b - 0.05]
    with Pool(A.procs) as pool:
        rows = pool.map(ages, sorted(jobs), chunksize=1)
    json.dump(rows, open(A.out, "w"), indent=1)
    for key in sorted({(x["run"], x["tag"].split("_")[0]) for x in rows}):
        g = [x for x in rows if (x["run"], x["tag"].split("_")[0]) == key]; b = max(g, key=lambda x: x["val"])
        rg = lambda k, s=1: f"{b[k]*s:.3g} [{min(x[k] for x in g)*s:.3g}, {max(x[k] for x in g)*s:.3g}]"
        print(f"{key[0]:22s} {b['tag']:15s} n={len(g)} MTT {rg('mtt_d')} d  median {rg('median_d')} d  Fyw90 {rg('fyw90',100)} %  lumped {rg('lumped',100)} %")
