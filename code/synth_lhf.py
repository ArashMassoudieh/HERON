"""Synthetic tracer truth on the Lower Hafren forcing: writes a copy of the input file with the stream tracers replaced.

Flow: the fitted Lower Hafren flow model (results/plynlimon/flow). Known SAS laws in u = S_T / (S + W0):
  ET 1-(1-u)^6 (young, finite density at u = 0); main store -> stream gamma (shape 0.6, scale 4.7);
  deep loss u^3 (old); fast store -> stream uniform.  W0 = (2000, 1300) mm, kappa_ET = 1, rain-Cl factor 1, offset 0.
Daily steps and 5-year age bins; rain days without a sample take the rain-weighted mean, as in run_sas_real.py. Stream samples
on the observed sampling days with Gaussian noise (Cl 0.7 mg/L, d18O 0.21 permil, the misfit of the real fits).
usage (repository root): python3 code/synth_lhf.py OUT.npz [--seed 1]
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resnet.model import ReservoirNet, Config, OUT
from resnet.store import load_results
from sligo_dataset import load_sligo
from sas.ages import AgeModel, UNIFORM, POWER, YOUNG, GAMMA, nse
LAWS = {"ET(R0)": (YOUNG, [6.0]), "R0->outlet": (GAMMA, [0.6, 4.7]), "R0->deep loss": (POWER, [3.0]), "R1->outlet": (UNIFORM, [])}
W0 = np.array([2000.0, 1300.0]); NOISE = dict(Cl=0.7, d18O=0.21); SRC, FLOW = "data/plynlimon_lhf_daily.npz", "results/plynlimon/flow"


def setup(src=SRC):
    z = dict(np.load(src, allow_pickle=True)); data = load_sligo(src); fm = load_results(FLOW); g = fm["args"]; fm = fm["final"]; st = fm["structure"]
    net = ReservoirNet(st, Config(scheme="implicit", substeps=g["substeps"], s_ref=g["s_ref"], q_ref=g["q_ref"], objective=g["objective"]))
    Q, S, F = net.predict(fm["theta"], data["P"], data["PET"]); b, _ = net.rain_b(fm["theta"])
    CP = np.array(z["CP"], float)
    for r in range(CP.shape[1]):
        bad = ~np.isfinite(CP[:, r]); ok = ~bad & (data["P"] > 0); CP[bad, r] = np.sum(CP[ok, r] * data["P"][ok]) / np.sum(data["P"][ok])
    return z, data, st, Q, S, F, b, CP


def truth_model(st, K, R=2):
    kinds = [LAWS[e.label()][0] for e in st.edges]; par = np.concatenate([np.log(LAWS[e.label()][1]) for e in st.edges])
    return AgeModel(st, kinds, np.ones((len(st.edges), R)), K=K), par


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--noise", default="0.7,0.21", help="Cl (mg/L), d18O (permil)"); A = ap.parse_args()
    NOISE = dict(zip(("Cl", "d18O"), map(float, A.noise.split(","))))
    z, data, st, Q, S, F, b, CP = setup(); am, par = truth_model(st, 1826)
    c0 = np.repeat((CP * data["P"][:, None]).sum(0)[:, None] / data["P"].sum(), st.n_res, axis=1)
    C = am.forward(par, data["P"], b, S, F, CP, c0, W0=W0)["C"]; names = [str(x) for x in z["tracers"]]; rng = np.random.default_rng(A.seed)
    obs = np.isfinite(np.array(z["CQ"], float)); Cn = np.where(obs, C + rng.normal(size=C.shape) * [NOISE[n] for n in names], np.nan)
    t = data["time"].astype("datetime64[D]"); lim = [np.datetime64(x) for x in ("2005-01-01", "2007-07-01", "2008-01-01", "2009-04-01")]
    for j, n in enumerate(names):
        print(n, "sd truth %.2f, sd real obs %.2f, samples %d" % (C[obs[:, j], j].std(), np.nanstd(np.array(z["CQ"], float)[:, j]), obs[:, j].sum()), "| NSE of the noise-free truth (ceiling) train/val/test", [round(float(nse(C[m, j], Cn[m, j])), 3) for a, c in zip(lim[:-1], lim[1:]) for m in [(t >= a) & (t < c)]])
    z["CQ"] = Cn; np.savez(A.out, **z); np.savez(A.out.replace(".npz", "_truth.npz"), C=C)
