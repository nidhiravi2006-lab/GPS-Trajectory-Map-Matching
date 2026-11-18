"""Candidate-level features (INFERENCE-SAFE: track + graph only).

No raw arc_id / node_id is used as a feature (ids are local to each graph).
Stationary / noisy headings: heading is computed from the central displacement
(i-1 -> i+1); if that displacement is < MIN_MOVE_M the heading is marked invalid
(heading_valid=0, cos_hd=0, abs_hd_deg=90 neutral fill).
Long gaps: dt values are capped at DT_CAP_S and context features do not look
across a gap larger than GAP_S (they fall back to the point's own distance).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_MOVE_M = 3.0
DT_CAP_S = 600.0
GAP_S = 30.0

FEATURES = [
    "dist", "rank", "dist_minus_min", "dist_ratio_min", "n_cand", "radius",
    "t", "overshoot_m", "seg_len",
    "heading_valid", "cos_hd", "abs_hd_deg",
    "speed_mps", "dt_prev", "dt_next", "disp_c",
    "out_deg_to", "in_deg_from", "has_reverse",
    "d_prev", "d_next", "d_ctx_mean", "prog_m", "prog_ratio",
]


def obs_kinematics(xy: np.ndarray, t: np.ndarray):
    n = len(xy)
    prev = np.r_[0, np.arange(n - 1)]
    nxt = np.r_[np.arange(1, n), n - 1]
    dt_prev = np.r_[np.nan, np.diff(t)]
    dt_next = np.r_[np.diff(t), np.nan]
    # do not use neighbours across long gaps
    gp = np.nan_to_num(dt_prev, nan=np.inf) > GAP_S
    gn = np.nan_to_num(dt_next, nan=np.inf) > GAP_S
    prev = np.where(gp, np.arange(n), prev)
    nxt = np.where(gn, np.arange(n), nxt)
    v = xy[nxt] - xy[prev]
    disp = np.hypot(v[:, 0], v[:, 1])
    head = np.arctan2(v[:, 0], v[:, 1])
    dtc = t[nxt] - t[prev]
    speed = np.where(dtc > 0, disp / np.where(dtc > 0, dtc, 1), 0.0)
    return dict(prev=prev, nxt=nxt, disp=disp, head=head, valid=disp >= MIN_MOVE_M, speed=speed,
                dt_prev=np.nan_to_num(np.minimum(dt_prev, DT_CAP_S), nan=0.0),
                dt_next=np.nan_to_num(np.minimum(dt_next, DT_CAP_S), nan=0.0))


def build_features(G, xy: np.ndarray, t: np.ndarray, cand: pd.DataFrame) -> pd.DataFrame:
    K = obs_kinematics(xy, t)
    f = cand.copy()
    o = f.obs.values
    a = f.arc.values
    dmin = f.groupby("obs")["dist"].transform("min").values
    f["dist_minus_min"] = f.dist.values - dmin
    f["dist_ratio_min"] = (f.dist.values + 1.0) / (dmin + 1.0)
    L = G.length[a]
    f["seg_len"] = L
    tr = f.t_raw.values
    f["overshoot_m"] = np.maximum(0, np.maximum(-tr, tr - 1)) * L
    hd = np.abs((K["head"][o] - G.bearing[a] + np.pi) % (2 * np.pi) - np.pi)
    valid = K["valid"][o]
    f["heading_valid"] = valid.astype(np.int8)
    f["cos_hd"] = np.where(valid, np.cos(hd), 0.0)
    f["abs_hd_deg"] = np.where(valid, np.rad2deg(hd), 90.0)
    f["speed_mps"] = K["speed"][o]
    f["dt_prev"] = K["dt_prev"][o]
    f["dt_next"] = K["dt_next"][o]
    f["disp_c"] = K["disp"][o]
    f["out_deg_to"] = G.out_deg[G.arcs[a, 1]]
    f["in_deg_from"] = G.in_deg[G.arcs[a, 0]]
    f["has_reverse"] = G.has_reverse[a].astype(np.int8)
    # temporal context: neighbours' distance to the same arc, along-arc progress
    dp, _, trp = G.project(xy[K["prev"][o]], a)
    dn, _, trn = G.project(xy[K["nxt"][o]], a)
    f["d_prev"] = dp
    f["d_next"] = dn
    n = len(xy)
    acc = f.dist.values.copy(); cnt = np.ones(len(f))
    for off in (-2, 2):
        j = np.clip(o + off, 0, n - 1)
        ok = (np.abs(t[j] - t[o]) <= GAP_S) & (j != o)
        dj, _, _ = G.project(xy[j], a)
        acc += np.where(ok, dj, 0); cnt += ok
    f["d_ctx_mean"] = (acc + dp + dn) / (cnt + 2)
    prog = (trn - trp) * L
    f["prog_m"] = prog
    f["prog_ratio"] = np.where(K["disp"][o] >= MIN_MOVE_M, prog / np.maximum(K["disp"][o], 1e-6), 0.0)
    return f


def model_input(f: pd.DataFrame) -> pd.DataFrame:
    """Feature matrix in the exact dtype used for training (float32, as stored in
    data/features/*.parquet). Tree split thresholds are learned on float32 values,
    so float64 input can flip borderline splits; always use this before predict."""
    return f[FEATURES].astype(np.float32)
