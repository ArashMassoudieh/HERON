"""Forward discretization error of the implicit step with the TRUE laws of the synthetic
example (two-way soil/groundwater exchange), and of a 'flashy' variant with 10x quickflow.
Each step size is compared with a reference of 480 implicit substeps per day.

usage (from this folder): python3 scheme_example.py ../results/scheme_example.json
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "code"))
from resnet.synthetic import forcing, simulate_truth  # noqa: E402

RISE = 0.5
P, PET = forcing(6, 0)
out = {}
for name, kq in [("synthetic catchment", 50.0), ("flashy", 500.0)]:
    ref, _, _ = simulate_truth(P, PET, 480, (50.0, 150.0), RISE, kq)
    rows = {}
    for sub, lab in [(1, "1 day"), (4, "6 h"), (24, "1 h")]:
        Q, S, _ = simulate_truth(P, PET, sub, (50.0, 150.0), RISE, kq)
        e = Q - ref
        rows[lab] = dict(nse_vs_reference=float(1 - (e ** 2).sum() / ((ref - ref.mean()) ** 2).sum()),
                         volume_error_pct=float(100 * e.sum() / ref.sum()), min_storage=float(S.min()))
        print(name, lab, rows[lab], flush=True)
    out[name] = rows
json.dump(out, open(sys.argv[1], "w"), indent=1)
