"""Candidate road segments per GPS observation (INFERENCE-SAFE: uses only
track + graph). Adaptive radius: try radii in order and stop at the first radius
that yields >= 1 candidate; keep the k_max nearest after collapsing arcs with an
identical (from, to) pair to their canonical id.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_RADII = (50.0, 100.0, 200.0)
DEFAULT_KMAX = 12


def generate_candidates(G, xy: np.ndarray, radii=DEFAULT_RADII, k_max: int = DEFAULT_KMAX) -> pd.DataFrame:
    n = len(xy)
    remaining = np.arange(n)
    parts = []
    radius_used = np.full(n, np.nan)
    for r in radii:
        if len(remaining) == 0:
            break
        hits = G.tree.query_ball_point(xy[remaining], r + G.index_slack)
        lens = np.fromiter((len(h) for h in hits), int, len(hits))
        if lens.sum() == 0:
            continue
        obs = np.repeat(remaining, lens)
        arc = G.canon[G.idx_arc[np.concatenate([h for h in hits if h]).astype(np.int64)]]
        pair = np.unique(obs * np.int64(G.n_arcs) + arc)
        obs, arc = pair // G.n_arcs, pair % G.n_arcs
        d, t, t_raw = G.project(xy[obs], arc)
        ok = d <= r
        df = pd.DataFrame(dict(obs=obs[ok], arc=arc[ok], dist=d[ok], t=t[ok], t_raw=t_raw[ok]))
        got = np.unique(df.obs.values)
        radius_used[got] = r
        parts.append(df)
        remaining = np.setdiff1d(remaining, got)
    if not parts:
        return pd.DataFrame(columns=["obs", "arc", "dist", "t", "t_raw", "rank", "n_cand", "radius"]), radius_used
    c = pd.concat(parts, ignore_index=True).sort_values(["obs", "dist", "arc"], kind="stable")
    c["rank"] = c.groupby("obs").cumcount()
    c = c[c["rank"] < k_max].reset_index(drop=True)
    c["n_cand"] = c.groupby("obs")["arc"].transform("size")
    c["radius"] = radius_used[c.obs.values]
    return c, radius_used
