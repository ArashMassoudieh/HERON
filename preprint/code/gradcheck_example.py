"""Gradient check for the preprint (implicit scheme only): adjoint vs forward sensitivities
(all parameters) vs central finite differences (18 parameters, always including the rain logit and
one weight of each return-flow edge),
for the blended objective at rho = 0, 0.5, 1 and 1 or 4 substeps.

usage (from this folder): python3 gradcheck_example.py ../results/gradcheck.json
"""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "code"))
from resnet.model import ReservoirNet, Structure, Edge, Config, OUT, INT, ET, LOSS  # noqa: E402
from resnet.synthetic import make_dataset  # noqa: E402

d = make_dataset(rise=0.5)
T = 3 * 365
P, PET, Qo = d["P"][:T], d["PET"][:T], d["Qobs"][:T]
mask = np.arange(T) >= 200
# four storages, ten fluxes: three in series with a deep loss, two-way exchange between each
# neighbouring pair of the series (return flows 1->0 and 2->1), plus a parallel fast store taking a share of rain
st = Structure(4, (Edge(0, ET), Edge(0, OUT), Edge(0, INT, 1), Edge(1, OUT), Edge(1, INT, 0), Edge(1, INT, 2),
                   Edge(2, OUT), Edge(2, INT, 1), Edge(2, LOSS), Edge(3, OUT)), (0, 3))
BACK = [j for j, e in enumerate(st.edges) if e.kind == INT and e.dst < e.src]
rows = []
for sub in [1, 4]:
    for rho in [0.0, 0.5, 1.0]:
        m = ReservoirNet(st, Config(scheme="implicit", substeps=sub, objective="hybrid", log_weight=rho))
        rng = np.random.default_rng(3)
        th = m.init_params(rng)
        t0 = time.time(); L, ga = m.loss_grad(th, P, PET, Qo, mask); ta = time.time() - t0
        t0 = time.time(); _, gf = m.loss_grad_forward(th, P, PET, Qo, mask); tf = time.time() - t0
        idx = np.append(rng.choice(m.n_params - 1, 15, replace=False), [j * m.p_e for j in BACK] + [m.n_params - 1])
        fd = []
        for k in idx:
            h = 1e-6 * max(1, abs(th[k]))
            tp, tm = th.copy(), th.copy(); tp[k] += h; tm[k] -= h
            fd.append((m.loss(tp, P, PET, Qo, mask) - m.loss(tm, P, PET, Qo, mask)) / (2 * h))
        fd = np.array(fd)
        rel = np.abs(ga[idx] - fd) / np.maximum(np.abs(fd), 1e-8)
        row = dict(substeps=sub, rho=rho, n_params=m.n_params, max_rel_fd=float(rel.max()),
                   median_rel_fd=float(np.median(rel)),
                   adj_vs_fwd=float(np.abs(gf - ga).max() / np.abs(ga).max()), t_adjoint=ta, t_forward=tf)
        print(row, flush=True)
        rows.append(row)
json.dump(rows, open(sys.argv[1], "w"), indent=1)
