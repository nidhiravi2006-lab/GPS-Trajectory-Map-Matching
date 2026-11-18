"""Road graph in local metric coordinates + spatial index over road segments.

Arcs are treated as DIRECTED straight segments from_node -> to_node (audit: ~92%
of arcs have a reverse twin, i.e. two-way roads are stored as two arcs; one-way
roads have one). Original arc_ids (row index in .arcs) are preserved everywhere.

Arcs sharing an identical (from, to) pair are geometrically indistinguishable;
`canon` maps every arc to the smallest arc_id with the same endpoint pair. This
is used for candidate de-duplication and for evaluation equivalence.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .geo import LocalProjection


class RoadGraph:
    def __init__(self, nodes_lonlat: np.ndarray, arcs: np.ndarray, proj: LocalProjection,
                 densify_step_m: float = 8.0):
        self.proj = proj
        self.nodes_ll = nodes_lonlat
        self.xy = proj.fwd(nodes_lonlat)
        self.arcs = arcs.astype(np.int64)
        self.n_nodes = len(nodes_lonlat)
        self.n_arcs = len(arcs)
        a, b = self.arcs[:, 0], self.arcs[:, 1]
        self.A = self.xy[a]
        self.B = self.xy[b]
        d = self.B - self.A
        self.length = np.hypot(d[:, 0], d[:, 1])
        self.bearing = np.arctan2(d[:, 0], d[:, 1])  # radians, 0 = north, clockwise
        self.out_deg = np.bincount(a, minlength=self.n_nodes)
        self.in_deg = np.bincount(b, minlength=self.n_nodes)
        # canonical id for identical (from, to) pairs
        key = a * (self.n_nodes + 1) + b
        order = np.lexsort((np.arange(self.n_arcs), key))
        first = np.empty(self.n_arcs, np.int64)
        ks = key[order]
        start = np.r_[True, ks[1:] != ks[:-1]]
        grp_first = order[np.maximum.accumulate(np.where(start, np.arange(len(order)), 0))]
        first[order] = grp_first
        self.canon = first
        # reverse twin exists?
        rkey = b * (self.n_nodes + 1) + a
        self.has_reverse = np.isin(rkey, key)
        # out-arcs adjacency (node -> arcs leaving it)
        self._build_out_lists()
        self._build_index(densify_step_m)

    def _build_out_lists(self):
        order = np.argsort(self.arcs[:, 0], kind="stable")
        counts = np.bincount(self.arcs[:, 0], minlength=self.n_nodes)
        self.out_ptr = np.r_[0, np.cumsum(counts)]
        self.out_arcs = order

    def out_of(self, node: int) -> np.ndarray:
        return self.out_arcs[self.out_ptr[node]:self.out_ptr[node + 1]]

    def _build_index(self, step):
        n_pts = np.maximum(1, np.ceil(self.length / step).astype(int)) + 1
        idx = np.repeat(np.arange(self.n_arcs), n_pts)
        offs = (np.arange(n_pts.sum()) - np.repeat(np.cumsum(n_pts) - n_pts, n_pts)) / np.repeat(n_pts - 1, n_pts)
        pts = self.A[idx] + offs[:, None] * (self.B[idx] - self.A[idx])
        self.idx_arc = idx
        self.tree = cKDTree(pts)
        self.index_slack = step / 2.0 + 1e-6

    def project(self, p: np.ndarray, arc_ids: np.ndarray):
        """Project point(s) p (n,2) onto arcs (n,) or point (2,) onto arcs (k,).
        Returns (distance_m, t_clipped, t_raw)."""
        A = self.A[arc_ids]
        AB = self.B[arc_ids] - A
        L2 = (AB ** 2).sum(-1)
        t_raw = ((p - A) * AB).sum(-1) / np.where(L2 > 0, L2, 1.0)
        t = np.clip(t_raw, 0.0, 1.0)
        q = A + t[..., None] * AB
        d = np.hypot(*(q - p).T) if q.ndim == 2 else np.hypot(*(q - p))
        return d, t, t_raw

    def arcs_near(self, p: np.ndarray, radius: float) -> np.ndarray:
        hits = self.tree.query_ball_point(p, radius + self.index_slack)
        if not hits:
            return np.empty(0, np.int64)
        return np.unique(self.idx_arc[hits])


def build_graph(track: np.ndarray, nodes: np.ndarray, arcs: np.ndarray, margin_m: float = 3000.0):
    """Build a RoadGraph for one trip. The projection is centred on the trip's GPS.
    Arc ids are preserved (no subsetting) so ids remain the original ones."""
    proj = LocalProjection.for_track(track)
    return RoadGraph(nodes, arcs, proj)
