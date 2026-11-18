"""Reference-constrained alignment: derives PROXY per-observation labels from the
reference route sequence. TRAINING-LABEL CONSTRUCTION AND EVALUATION ONLY.
Never imported by the inference pipeline (see tests/test_pipeline.py).

Why this is needed: .route is a chronological list of arc_ids (e.g. trip
00000001: 1,315 GPS points vs 525 route entries). No official per-observation
alignment is supplied, so we derive one.

Method (monotone DP / HMM over route positions):
  * State for observation i = a position j in the route sequence (not an arc id),
    so repeated traversals of the same arc are distinct states.
  * Allowed states: route positions whose arc lies within `radius_m` of the point.
  * Cost(i, j) = d(i, j)^2 / (2 sigma^2)                       (closeness)
              + |(s_j - s_prev) - gps_path_len(prev -> i)| / beta  (progress consistency)
    where s is the along-route distance of the projected point.
  * Order constraint: j >= j_prev (the vehicle cannot go back in the route).
  * Points with no route arc within radius are UNALIGNED (label -1): the reference
    route does not cover them; they are reported separately, never silently dropped.
Output labels are proxy labels, not supplied ground truth.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

UNALIGNED = -1


def align_trip(G, xy: np.ndarray, route: np.ndarray, radius_m: float = 50.0,
               sigma_m: float = 10.0, beta_m: float = 20.0, step_m: float = 5.0):
    n = len(xy)
    R = len(route)
    L = G.length[route]
    s0 = np.r_[0.0, np.cumsum(L)[:-1]]
    # spatial index over route positions
    npts = np.maximum(1, np.ceil(L / step_m).astype(int)) + 1
    rid = np.repeat(np.arange(R), npts)
    offs = (np.arange(npts.sum()) - np.repeat(np.cumsum(npts) - npts, npts)) / np.repeat(npts - 1, npts)
    A, B = G.A[route], G.B[route]
    pts = A[rid] + offs[:, None] * (B[rid] - A[rid])
    tree = cKDTree(pts)
    hits = tree.query_ball_point(xy, radius_m + step_m / 2)

    steps = np.r_[0.0, np.hypot(*np.diff(xy, axis=0).T)]
    cum_gps = np.cumsum(steps)

    states_j, states_s, states_d, cost, back = [], [], [], [], []
    last = -1
    for i in range(n):
        h = hits[i]
        if not h:
            states_j.append(None); states_s.append(None); states_d.append(None); cost.append(None); back.append(None)
            continue
        j = np.unique(rid[h])
        d, t, _ = G.project(xy[i], route[j])
        keep = d <= radius_m
        j, d, t = j[keep], d[keep], t[keep]
        if len(j) == 0:
            states_j.append(None); states_s.append(None); states_d.append(None); cost.append(None); back.append(None)
            continue
        s = s0[j] + t * L[j]
        emit = d ** 2 / (2 * sigma_m ** 2)
        if last < 0:
            c = emit.copy(); b = np.full(len(j), -1)
        else:
            jp, sp, cp = states_j[last], states_s[last], cost[last]
            gps = cum_gps[i] - cum_gps[last]
            trans = np.abs((s[:, None] - sp[None, :]) - gps) / beta_m
            trans = np.where(j[:, None] >= jp[None, :], trans, np.inf)
            tot = cp[None, :] + trans
            b = np.argmin(tot, axis=1)
            c = emit + tot[np.arange(len(j)), b]
            if not np.isfinite(c).any():  # nothing reachable in order: restart chain
                c = emit.copy(); b = np.full(len(j), -1)
        states_j.append(j); states_s.append(s); states_d.append(d); cost.append(c); back.append((last, b))
        last = i

    label_pos = np.full(n, UNALIGNED)
    label_dist = np.full(n, np.nan)
    # backtrack from last aligned point
    i = last
    if i >= 0:
        k = int(np.argmin(cost[i]))
        while i >= 0:
            label_pos[i] = states_j[i][k]
            label_dist[i] = states_d[i][k]
            prev, b = back[i]
            if prev < 0 or b[k] < 0:
                # chain restart: continue from best state of previous aligned point
                if prev >= 0:
                    k = int(np.argmin(cost[prev]))
                i = prev
                continue
            k = int(b[k]); i = prev
    label_arc = np.where(label_pos >= 0, route[np.maximum(label_pos, 0)], UNALIGNED)
    return label_arc, label_pos, label_dist
