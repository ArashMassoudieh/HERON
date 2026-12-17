"""Check the analytic gradients (adjoint and forward sensitivity) against
central finite differences, for both time-stepping schemes."""
import json, sys, time
import numpy as np
from resnet.model import ReservoirNet, Structure, Edge, Config, OUT, INT, ET, LOSS
from resnet.synthetic import make_dataset

d = make_dataset()
T = 3 * 365
P, PET, Qo = d["P"][:T], d["PET"][:T], d["Qobs"][:T]
mask = np.arange(T) >= 200
# three storages, seven fluxes, and rain split between R0 and a parallel fast store R3
st = Structure(4, (Edge(0, ET), Edge(0, OUT), Edge(0, INT, 1), Edge(1, OUT), Edge(1, INT, 2), Edge(2, OUT), Edge(2, LOSS),
                   Edge(3, OUT)), (0, 3))
rows = []
for scheme, sub, obj in [("implicit", 1, "nse"), ("explicit", 1, "nse"), ("implicit", 4, "nse"), ("explicit", 4, "nse"),
                         ("implicit", 1, "lognse"), ("implicit", 4, "lognse"), ("explicit", 4, "lognse"),
                         ("implicit", 1, "hybrid"), ("explicit", 4, "hybrid")]:
    m = ReservoirNet(st, Config(scheme=scheme, substeps=sub, objective=obj, log_weight=0.3))
    rng = np.random.default_rng(3)
    th = m.init_params(rng)
    t0 = time.time(); L, ga = m.loss_grad(th, P, PET, Qo, mask); ta = time.time() - t0
    t0 = time.time(); L2, gf = m.loss_grad_forward(th, P, PET, Qo, mask); tf = time.time() - t0
    idx = np.append(rng.choice(m.n_params - 1, 11, replace=False), m.n_params - 1)  # always include the rain share
    fd = []
    for k in idx:
        h = 1e-6 * max(1, abs(th[k]))
        tp, tm = th.copy(), th.copy(); tp[k] += h; tm[k] -= h
        fd.append((m.loss(tp, P, PET, Qo, mask) - m.loss(tm, P, PET, Qo, mask)) / (2 * h))
    fd = np.array(fd)
    rel_adj = np.abs(ga[idx] - fd) / np.maximum(np.abs(fd), 1e-8)
    rel_fwd = np.abs(gf - ga).max() / np.abs(ga).max()
    print(f"{scheme}, substeps={sub}, objective={obj}: params={m.n_params} adjoint {ta:.2f}s forward-sens {tf:.2f}s")
    for k, a, f_, r in zip(idx, ga[idx], fd, rel_adj):
        print(f"   theta[{k:3d}] adjoint={a: .6e} FD={f_: .6e} rel.err={r:.1e}")
    print(f"   max rel err adjoint vs FD = {rel_adj.max():.2e};  max |adj - fwd| / max|grad| = {rel_fwd:.2e}")
    mp = ReservoirNet(st, Config(scheme=scheme, substeps=sub, objective=obj, log_weight=0.3, use_c=False))
    Lp, gp = mp.loss_grad(th, P, PET, Qo, mask)
    c_vs_py = float(np.abs(gp - ga).max() / np.abs(ga).max())
    print(f"   compiled vs pure-Python loops: {c_vs_py:.1e}")
    rows.append(dict(scheme=scheme, substeps=sub, objective=obj, compiled_vs_python=c_vs_py, n_params=m.n_params, max_rel_err_adjoint_vs_fd=float(rel_adj.max()),
                     median_rel_err_adjoint_vs_fd=float(np.median(rel_adj)),
                     adjoint_vs_forward=float(rel_fwd), t_adjoint=ta, t_forward=tf))
json.dump(rows, open(sys.argv[1] if len(sys.argv) > 1 else "gradcheck.json", "w"), indent=1)
