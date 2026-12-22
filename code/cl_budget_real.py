"""Chloride budget of run_sas_real.py fits (forward runs only).

For each period: rain Cl x f, Cl leaving with Q, with ET (kappa share) and with the deep loss, and the change of
the Cl store (kg/ha/yr; mg/L x mm = 0.01 kg/ha). 'f0 budget' is the f that would close the same budget if the deep loss
carried no Cl and nothing else changed. 'f0 rerun' reruns the ages with kappa = 0 on the deep loss (so its Cl stays
in the store and concentrates) and takes the f with the least squared error on the training stream samples.

usage (from the repository root): python3 code/cl_budget_real.py RUNDIR:TAG [...]
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resnet.model import ReservoirNet, Structure, Edge, Config, INT, OUT, ET, LOSS
from resnet.store import load_results
from sligo_dataset import load_sligo
from sas.ages import AgeModel, LEARNED, POWER, GAMMA, UNIFORM, nse
KIND = dict(learned=LEARNED, powerlaw=POWER, gamma=GAMMA, uniform=UNIFORM)

for arg in sys.argv[1:]:
    run, tag = arg.split(":")
    r = json.load(open(f"{run}/results.json")); a = r["args"]; fit = next(x for x in r["fits"] if x["tag"] == tag)
    z = np.load(a["data"]); data = load_sligo(a["data"]); t = data["time"].astype("datetime64[D]"); T = len(t)
    ic = list(z["tracers"]).index("Cl")
    CP, Cobs = np.array(z["CP"][:, ic], float), np.array(z["CQ"][:, ic], float)
    bad = ~np.isfinite(CP); ok = ~bad & (data["P"] > 0); CP[bad] = np.sum(CP[ok] * data["P"][ok]) / np.sum(data["P"][ok])
    L = load_results(a["flow"]); g = L["args"]; fm = L["final"]; st0 = fm["structure"]
    net = ReservoirNet(st0, Config(scheme="implicit", substeps=g["substeps"], s_ref=g["s_ref"], q_ref=g["q_ref"], objective=g["objective"]))
    Q, S0, F = net.predict(fm["theta"], data["P"], data["PET"]); b0, _ = net.rain_b(fm["theta"])
    order = r["reservoir_order"]; new = {o: k for k, o in enumerate(order)}
    st = Structure(st0.n_res, tuple(Edge(new[e.src], e.kind, new[e.dst] if e.kind == INT else e.dst) for e in st0.edges), tuple(new[i] for i in st0.rain_to))
    N, E = st.n_res, len(st.edges); kinds = np.array([e.kind for e in st.edges])
    am = AgeModel(st, [KIND[tag.split("_")[0]]] * E, np.ones((E, 1)), K=a["K"], h=1.0, H=a["H"])
    par = np.array(fit["params"][:am.n_params]); W0 = np.array(fit["W0"]); f = fit["input_factor"]
    c0 = np.full((1, N), r["c0"][ic])

    def go(rain, init, kloss):
        k = np.ones((E, 1)); k[kinds == ET] = fit["kappa_et"]; k[kinds == LOSS] = kloss
        o = am.forward(par, data["P"], b0[order], S0[:, order], F, rain[:, None], init, store=True, flux_conc=True, W0=W0, kappa=k)
        M = (o["c"][:, 0] * np.diff(o["s"], axis=2, prepend=0)).sum((1, 2))
        return o["C"][:, 0], F * o["Cflux"][:, :, 0] * k[:, 0], M
    C, G, M = go(CP * f, c0, 1.0)
    sp = [np.datetime64(x) for x in a["tracer_split"].split(",")]
    per = {"train": (sp[0], sp[1]), "test": (sp[2], sp[3])}
    print(f"== {os.path.basename(run)} {tag}: f {f:.3f}, kappa_ET {fit['kappa_et']:.3f}, W0 {W0.round().tolist()}, eps {fit['offset']:.3f}")
    # rerun without Cl in the deep loss: C is linear in (rain, initial store)
    c_r, G_r, M_r = go(CP, np.zeros_like(c0), 0.0); c_i, G_i, M_i = go(np.zeros(T), c0, 0.0)
    m = (t >= sp[0]) & (t < sp[1]) & np.isfinite(Cobs)
    f0 = float(np.sum(c_r[m] * (Cobs[m] - c_i[m])) / np.sum(c_r[m] ** 2)); Cn = f0 * c_r + c_i
    for nm, (x, y) in per.items():
        w = np.flatnonzero((t >= x) & (t < y)); u = 0.01 * 365.25 / len(w); s = slice(w[0], w[-1] + 1)
        rain = float((data["P"] * CP)[s].sum()); inn = f * rain
        out = {n: float(G[s][:, kinds == kk].sum()) for n, kk in (("Q", OUT), ("ET", ET), ("deep loss", LOSS))}
        dM = float(M[w[-1] + 1] - M[w[0]])
        wat = {n: float(F[s][:, kinds == kk].sum()) * 365.25 / len(w) for n, kk in (("Q", OUT), ("ET", ET), ("deep loss", LOSS))}
        qo = data["Qobs"][s]; mo = np.isfinite(qo)
        f_b = (out["Q"] + out["ET"] + dM) / rain
        print(f"  {nm}: rain {rain*u:.0f} x f = {inn*u:.0f} | " + " ".join(f"{k} {v*u:.0f} ({100*v/inn:.0f}%)" for k, v in out.items()) + f" | store change {dM*u:+.0f} ({100*dM/inn:+.0f}%)"
              f" | residual {(inn-sum(out.values())-dM)/inn:.1e} | f0 budget {f_b:.2f}, without the store change {(out['Q']+out['ET'])/rain:.2f}, Q only {out['Q']/rain:.2f}")
        print(f"     water mm/yr: P {data['P'][s].sum()*365.25/len(w):.0f} " + " ".join(f"{k} {v:.0f}" for k, v in wat.items()) + f" Qobs {qo[mo].mean()*365.25:.0f}; mean Cl store / conc: {M[w].mean()*0.01:.0f} kg/ha")
    te = (t >= sp[2]) & (t < sp[3])
    print(f"  no Cl in deep loss, rerun: f0 = {f0:.2f}; Cl NSE train {nse(Cn[(t>=sp[0])&(t<sp[1])], Cobs[(t>=sp[0])&(t<sp[1])]):.2f}, test {nse(Cn[te], Cobs[te]):.2f} (fit: {fit['skill']['train']['Cl']:.2f}, {fit['skill']['test']['Cl']:.2f})")
