"""Evaluation module (server-side / offline only). May read reference routes.
Never imported by pathsnap.inference.

Metric definitions
------------------
Candidate-level (rows = candidates of proxy-labelled observations):
  accuracy, precision/recall/F1 of the positive class, macro F1 over {0,1}, log loss.
Observation-level Top-1 (PROXY labels):
  denominator = all observations with a proxy label (aligned obs), INCLUDING
  candidate misses (counted as wrong) and observations with no candidates.
  Correct when predicted arc's canonical id == proxy label's canonical id.
Candidate miss rate: aligned obs whose proxy arc is not in their candidate set / aligned obs.
Route continuity (no labels needed): over consecutive observation pairs (dt <= 30 s)
  that both have a prediction, fraction where the second arc equals the first or is
  reachable from the first's end node within MAX_HOPS directed arcs.
Route-level (independent of proxy labels; uses only the reference .route):
  predicted route = canonical arcs of the prediction (plus connecting arcs for HMM);
  length-weighted precision = len(pred ∩ ref) / len(pred), recall = len(pred ∩ ref) / len(ref), F1.
Aggregates: 'obs-weighted' pools observations across trips; 'trip-mean' averages per-trip values.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score

MAX_HOPS = 3
GAP_S = 30.0


def candidate_metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    pc = np.clip(p, 1e-7, 1 - 1e-7)
    return dict(cand_accuracy=accuracy_score(y, yhat), cand_precision=precision_score(y, yhat, zero_division=0),
                cand_recall=recall_score(y, yhat, zero_division=0), cand_f1=f1_score(y, yhat, zero_division=0),
                cand_macro_f1=f1_score(y, yhat, average="macro"), log_loss=log_loss(y, pc, labels=[0, 1]))


def classifier_top1(df: pd.DataFrame, score: np.ndarray) -> pd.DataFrame:
    """Per-observation argmax prediction. Returns one row per (trip_id, obs) present in df."""
    d = df[["trip_id", "obs", "arc"]].assign(s=score)
    idx = d.groupby(["trip_id", "obs"], sort=False)["s"].idxmax()
    return d.loc[idx, ["trip_id", "obs", "arc", "s"]].rename(columns={"arc": "pred_arc"}).reset_index(drop=True)


def top1_from_predictions(pred_arc: np.ndarray, label_arc: np.ndarray) -> dict:
    """pred_arc/label_arc: per-observation canonical arcs (-1 = none). Only aligned obs count."""
    al = label_arc >= 0
    n = int(al.sum())
    correct = int(((pred_arc == label_arc) & al).sum())
    return dict(n_aligned=n, top1=correct / max(n, 1), n_correct=correct)


def reachable_within(G, a: int, b: int, max_hops: int = MAX_HOPS, cache=None) -> bool:
    if a == b or G.canon[a] == G.canon[b]:
        return True
    key = (a, max_hops)
    if cache is not None and key in cache:
        return b in cache[key]
    seen = set()
    start = G.arcs[a, 1]
    q = deque([(start, 0)])
    visited_nodes = {start}
    while q:
        node, h = q.popleft()
        for e in G.out_of(node):
            seen.add(int(e)); seen.add(int(G.canon[e]))
            nn = G.arcs[e, 1]
            if h + 1 < max_hops and nn not in visited_nodes:
                visited_nodes.add(nn); q.append((nn, h + 1))
    if cache is not None:
        cache[key] = seen
    return b in seen


def route_continuity(G, pred_arc: np.ndarray, t: np.ndarray) -> dict:
    ok_pairs = 0; tot = 0; cache = {}
    for i in range(1, len(pred_arc)):
        a, b = pred_arc[i - 1], pred_arc[i]
        if a < 0 or b < 0 or t[i] - t[i - 1] > GAP_S:
            continue
        tot += 1
        ok_pairs += reachable_within(G, int(a), int(b), cache=cache)
    return dict(continuity=ok_pairs / max(tot, 1), n_pairs=tot, n_breaks=tot - ok_pairs)


def route_overlap(G, pred_route_arcs: np.ndarray, ref_route: np.ndarray) -> dict:
    """Length-weighted overlap of canonical arc sets (direction-aware)."""
    P = set(G.canon[np.asarray(pred_route_arcs, np.int64)].tolist()) if len(pred_route_arcs) else set()
    R = set(G.canon[np.asarray(ref_route, np.int64)].tolist())
    L = lambda s: float(G.length[list(s)].sum()) if s else 0.0  # noqa: E731
    inter = L(P & R)
    prec = inter / L(P) if P else 0.0
    rec = inter / L(R) if R else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return dict(route_precision=prec, route_recall=rec, route_f1=f1)
