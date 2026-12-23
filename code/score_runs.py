"""Score the final model of each growth run on the 2018 test year: NSE, log-NSE, KGE, PBIAS and peak ratio
(median simulated/observed peak over the 10 largest observed peaks at least 72 h apart).
Usage: python3 code/score_runs.py   (prints one JSON line per run that has models.json)"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resnet.model import ReservoirNet, Config
from resnet.store import load_results
from resnet.growth import evaluate
from sligo_dataset import load_sligo
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
def event_peaks(q, qo, mk, k=10, sep=72):
    idx = np.where(mk)[0]; order = idx[np.argsort(-qo[idx])]; picked = []
    for i in order:
        if all(abs(i - j) > sep for j in picked): picked.append(i)
        if len(picked) == k: break
    return float(np.median([q[max(0, i - 6):i + 7].max() / qo[i] for i in picked]))
D = {"sligo": f"{H}/data/sligo_hourly.npz", "01591400": f"{H}/contrast/data/usgs01591400_hourly.npz", "11481200": f"{H}/contrast/data/usgs11481200_hourly.npz"}
runs = [("Sligo ref (w=0)", "results/sligo", "sligo"), ("Sligo ref (w=1)", "results/sligo_logq", "sligo"),
        ("Sligo back-edge", "results/backedge/sligo_logq", "sligo"),
        ("Cattail ref", "contrast/results/usgs01591400", "01591400"), ("Cattail back-edge", "results/backedge/usgs01591400", "01591400"),
        ("Little River ref", "contrast/results/usgs11481200", "11481200"), ("Little River back-edge", "results/backedge/usgs11481200", "11481200")]
for tw in ["sligo_w0", "sligo_w1", "usgs01591400_w1", "usgs11481200_w1"]:
    runs.append((f"two-way {tw}", f"results/twoway/{tw}", "sligo" if "sligo" in tw else tw[4:12]))
cache = {}
for name, R, dk in runs:
    R = os.path.join(H, R)
    if not os.path.exists(os.path.join(R, "models.json")): print(f"{name}: no models.json (not finished)"); continue
    res = load_results(R)
    if "final" not in res: print(f"{name}: no final model"); continue
    data = cache.setdefault(dk, load_sligo(D[dk]))
    a = res["args"]
    cfg = Config(scheme="implicit", substeps=a["substeps"], s_ref=a["s_ref"], q_ref=a["q_ref"],
                 objective=a.get("objective", "nse"), log_weight=a.get("log_weight", 0.5))
    fin = res["final"]; st = fin["structure"]
    met, Q, S, F = evaluate(st, cfg, data, fin["theta"])
    mk = data["masks"]["test"] & np.isfinite(data["Qobs"])
    pk = event_peaks(Q, data["Qobs"], mk)
    m = met["test"]
    print(json.dumps(dict(run=name, obj=a.get("objective", "nse"), lw=a.get("log_weight"), structure=st.describe(), params=ReservoirNet(st, cfg).n_params,
        nse=round(m["nse"], 3), lognse=round(m["lognse"], 3), kge=round(m["kge"], 3), pbias=round(m["pbias"], 1), peak=round(pk, 3), val_nse=round(met["val"]["nse"],3), val_lognse=round(met["val"]["lognse"],3))))
