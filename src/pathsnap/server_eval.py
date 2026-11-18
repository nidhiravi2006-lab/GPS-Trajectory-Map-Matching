"""Server-side evaluation used by the API AFTER prediction. Reads the reference route
(and derives proxy labels) — never called by the predictor and never returns the
reference geometry or labels, only aggregate metrics."""
from __future__ import annotations

import numpy as np

from .align import align_trip
from .evaluate import route_continuity, route_overlap, top1_from_predictions  # noqa: F401 (re-exported)
from .io import load_reference_route


def evaluate_prediction(trip_id, partition, root, G, xy, t, pred_arcs, route_arcs) -> dict:
    m = dict(route_continuity(G, np.asarray(pred_arcs), t))
    try:
        ref = load_reference_route(trip_id, partition, root)
    except FileNotFoundError:
        m["reference_available"] = False
        return m
    return score_against_reference(G, xy, t, pred_arcs, route_arcs, ref, m)


def score_against_reference(G, xy, t, pred_arcs, route_arcs, ref, m=None) -> dict:
    """Score a finished prediction against a reference arc sequence (server-side file
    or a user-uploaded .route). Called only AFTER prediction."""
    m = dict(route_continuity(G, np.asarray(pred_arcs), t)) if m is None else m
    ref = np.asarray(ref, np.int64).ravel()
    if len(ref) == 0 or ref.min() < 0 or ref.max() >= G.n_arcs:
        raise ValueError(f"reference route has arc ids outside 0..{G.n_arcs - 1}")
    m["reference_available"] = True
    lab, _, _ = align_trip(G, xy, ref)
    lab = np.where(lab >= 0, G.canon[np.maximum(lab, 0)], -1)
    m.update(top1_from_predictions(np.asarray(pred_arcs), lab))
    m["proxy_label_coverage"] = float(np.mean(lab >= 0))
    m.update(route_overlap(G, np.asarray(route_arcs, np.int64), ref))
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in m.items()}
