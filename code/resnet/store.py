"""Save and load fitted models as plain JSON (no pickle): structures as edge lists,
parameters as float lists. JSON floats round-trip exactly."""
import json, os
import numpy as np
from .model import Structure, Edge


def _enc(o):
    if isinstance(o, Structure):
        return {"__structure__": True, "n_res": o.n_res, "rain_to": list(o.rain_to),
                "edges": [{"src": e.src, "kind": e.kind, "dst": e.dst} for e in o.edges]}
    if isinstance(o, np.ndarray):
        return {"__array__": o.tolist()}
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, dict):
        return {k: _enc(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_enc(v) for v in o]
    return o


def _dec(o):
    if isinstance(o, dict):
        if o.get("__structure__"):
            return Structure(o["n_res"], tuple(Edge(e["src"], e["kind"], e["dst"]) for e in o["edges"]), tuple(o["rain_to"]))
        if "__array__" in o:
            return np.array(o["__array__"], dtype=float)
        return {k: _dec(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_dec(v) for v in o]
    return o


def save_results(outdir, res):
    with open(os.path.join(outdir, "models.json"), "w") as f:
        json.dump(_enc(res), f)


def load_results(outdir):
    """Load a run directory: models.json (current format), or results.pkl from older runs."""
    p = os.path.join(outdir, "models.json")
    if os.path.exists(p):
        return _dec(json.load(open(p)))
    import pickle
    return pickle.load(open(os.path.join(outdir, "results.pkl"), "rb"))
