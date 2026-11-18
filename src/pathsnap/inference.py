"""End-to-end prediction pipeline. Inputs: track, nodes, arcs + fitted artifacts.
Must NOT import pathsnap.align / pathsnap.evaluate or read reference-route files
(enforced by tests/test_pipeline.py)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np

from .candidates import generate_candidates
from .features import FEATURES, build_features, model_input
from .graph import build_graph
from .hmm import HMMConfig, decode
from .io import TripInputs


class Predictor:
    def __init__(self, artifact_dir: str | Path):
        d = Path(artifact_dir)
        meta = json.loads((d / "final_model.json").read_text())
        self.meta = meta
        self.model = joblib.load(d / meta["model_file"])
        self.features = meta["features"]
        assert self.features == FEATURES, "feature list mismatch between artifact and code"
        self.cand_cfg = meta["candidates"]
        self.hmm_cfg = HMMConfig(**meta["hmm"])

    def predict(self, T: TripInputs, use_hmm: bool = True) -> dict:
        timing = {}
        t0 = time.perf_counter()
        G = build_graph(T.track, T.nodes, T.arcs)
        xy = G.proj.fwd(T.track[:, :2]); t = T.track[:, 2]
        timing["graph_s"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        cand, _ = generate_candidates(G, xy, radii=tuple(self.cand_cfg["radii"]), k_max=self.cand_cfg["k_max"])
        f = build_features(G, xy, t, cand)
        timing["candidates_features_s"] = time.perf_counter() - t1
        t2 = time.perf_counter()
        p = self.model.predict_proba(model_input(f))[:, 1] if len(f) else np.empty(0)
        timing["classifier_s"] = time.perf_counter() - t2
        n = len(xy)
        clf_arc = np.full(n, -1)
        if len(f):
            best = f.assign(p=p).sort_values(["obs", "p"], ascending=[True, False]).drop_duplicates("obs")
            clf_arc[best.obs.values] = best.arc.values
        out = dict(trip_id=T.trip_id, n_obs=n, clf_arc=clf_arc, G=G, xy=xy, t=t)
        if use_hmm:
            t3 = time.perf_counter()
            res = decode(G, xy, t, f.obs.values, f.arc.values, f.t.values, p, self.hmm_cfg)
            timing["hmm_s"] = time.perf_counter() - t3
            out.update(hmm_arc=res.arc, status=res.status, route_segments=res.route_segments,
                       n_restarts=res.n_restarts, n_dijkstra=res.n_dijkstra)
        timing["total_s"] = time.perf_counter() - t0
        out["timing"] = timing
        return out


def segments_to_lonlat(G, segments):
    """Polylines (lists of [lat, lon]) following the decoded arcs node-to-node."""
    lines = []
    for seg in segments:
        if not seg:
            continue
        nodes = [int(G.arcs[seg[0], 0])] + [int(G.arcs[a, 1]) for a in seg]
        ll = G.nodes_ll[nodes]
        lines.append([[float(la), float(lo)] for lo, la in ll])
    return lines
