"""HMM map-matching with log-space Viterbi (INFERENCE-SAFE: graph + classifier only).

Hidden states  : candidate road segments (canonical arc_id + projected position t)
                 of each observation that has candidates.
Emission       : w_emit * log( p_k / sum_j p_j ), p = classifier P(correct) of the
                 observation's candidates (per-observation normalisation turns the
                 independent binary scores into a distribution over that point's
                 candidates; floor P_FLOOR avoids log(0)).
Transition     : network distance d_net between the projected positions on the two
                 candidate arcs (bounded Dijkstra over DIRECTED arcs) compared with the
                 straight-line GPS distance d_gps:  -|d_net - d_gps| / beta.
                 Same-arc moves use (t_b - t_a) * len; small backward moves on the same
                 arc (GPS jitter, <= back_tol_m) are allowed with their length as penalty.
                 Unreachable within d_max = max(v_max * dt, 2*d_gps) + slack -> -inf.
Gaps / breaks  : if dt > gap_break_s, or no finite transition exists, the chain is
                 restarted (new segment, status 'restart'). Observations with no
                 candidates get status 'no_candidates' and no arc.
Output route   : matched arcs joined by the shortest connecting arcs found by the same
                 Dijkstra; segments across restarts are NOT joined by straight lines.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np

P_FLOOR = 1e-6


@dataclass
class HMMConfig:
    beta: float = 10.0
    w_emit: float = 1.0
    v_max: float = 45.0
    slack_m: float = 60.0
    back_tol_m: float = 15.0
    gap_break_s: float = 120.0

    def to_dict(self):
        return dict(self.__dict__)


class PathCache:
    """Bounded Dijkstra from a node, cached by (node, radius bucket)."""

    def __init__(self, G):
        self.G = G
        self.cache = {}
        self.n_searches = 0

    def search(self, src: int, limit: float):
        bucket = 50.0 * np.ceil(limit / 50.0)
        hit = self.cache.get(src)
        if hit is not None and hit[0] >= bucket:
            return hit[1], hit[2]
        self.n_searches += 1
        G = self.G
        dist = {src: 0.0}
        pred = {}
        h = [(0.0, src)]
        while h:
            d, u = heapq.heappop(h)
            if d > dist.get(u, np.inf) or d > bucket:
                continue
            for e in G.out_of(u):
                v = int(G.arcs[e, 1]); nd = d + G.length[e]
                if nd <= bucket and nd < dist.get(v, np.inf):
                    dist[v] = nd; pred[v] = int(e); heapq.heappush(h, (nd, v))
        self.cache[src] = (bucket, dist, pred)
        return dist, pred

    def path_arcs(self, src: int, dst: int, limit: float):
        dist, pred = self.search(src, limit)
        if dst not in dist:
            return None
        arcs = []
        v = dst
        while v != src:
            e = pred[v]; arcs.append(e); v = int(self.G.arcs[e, 0])
        return arcs[::-1]


@dataclass
class DecodeResult:
    obs: np.ndarray            # observation indices (all observations of the trip)
    arc: np.ndarray            # decoded canonical arc per observation (-1 if none)
    status: list               # 'ok' | 'restart' | 'no_candidates'
    route_segments: list = field(default_factory=list)  # list of arc-id lists (connected pieces)
    n_restarts: int = 0
    n_dijkstra: int = 0


def decode(G, xy: np.ndarray, t: np.ndarray, cand_obs: np.ndarray, cand_arc: np.ndarray,
           cand_t: np.ndarray, cand_p: np.ndarray, cfg: HMMConfig = HMMConfig()) -> DecodeResult:
    n = len(xy)
    order = np.argsort(cand_obs, kind="stable")
    cand_obs, cand_arc, cand_t, cand_p = cand_obs[order], cand_arc[order], cand_t[order], cand_p[order]
    bounds = np.searchsorted(cand_obs, np.arange(n + 1))
    pc = PathCache(G)
    L = G.length

    status = ["no_candidates"] * n
    steps = []  # (obs, arcs, ts, score, back) for observations with candidates
    prev = None
    n_restarts = 0
    for i in range(n):
        lo, hi = bounds[i], bounds[i + 1]
        if hi == lo:
            continue
        arcs = cand_arc[lo:hi]; ts = cand_t[lo:hi]
        p = np.maximum(cand_p[lo:hi], P_FLOOR)
        emit = cfg.w_emit * np.log(p / p.sum())
        if prev is None:
            steps.append((i, arcs, ts, emit, None)); status[i] = "restart"; n_restarts += 1; prev = len(steps) - 1
            continue
        pi, parcs, pts, pscore, _ = steps[prev]
        dt = t[i] - t[pi]
        if dt > cfg.gap_break_s:
            steps.append((i, arcs, ts, emit, None)); status[i] = "restart"; n_restarts += 1; prev = len(steps) - 1
            continue
        dg = float(np.hypot(*(xy[i] - xy[pi])))
        limit = max(cfg.v_max * max(dt, 1.0), 2 * dg) + cfg.slack_m
        trans = np.full((len(parcs), len(arcs)), -np.inf)
        for a_i, (a, ta) in enumerate(zip(parcs, pts)):
            rem = (1.0 - ta) * L[a]
            dist = None
            for b_i, (b, tb) in enumerate(zip(arcs, ts)):
                if a == b:
                    dd = (tb - ta) * L[a]
                    if dd < -cfg.back_tol_m:
                        continue
                    dnet = abs(dd) if dd >= 0 else -dd * 2
                else:
                    if dist is None:
                        dist, _ = pc.search(int(G.arcs[a, 1]), limit - rem)
                    sp = dist.get(int(G.arcs[b, 0]))
                    if sp is None:
                        continue
                    dnet = rem + sp + tb * L[b]
                    if dnet > limit:
                        continue
                trans[a_i, b_i] = -abs(dnet - dg) / cfg.beta
        tot = pscore[:, None] + trans
        back = np.argmax(tot, axis=0)
        best = tot[back, np.arange(len(arcs))]
        if not np.isfinite(best).any():
            steps.append((i, arcs, ts, emit, None)); status[i] = "restart"; n_restarts += 1
        else:
            steps.append((i, arcs, ts, best + emit, back)); status[i] = "ok"
        prev = len(steps) - 1

    out = np.full(n, -1)
    if steps:
        k = int(np.argmax(steps[-1][3]))
        for s in range(len(steps) - 1, -1, -1):
            i, arcs, ts, score, back = steps[s]
            if not np.isfinite(score[k]):
                k = int(np.argmax(score))
            out[i] = arcs[k]
            if back is None:
                if s > 0:
                    k = int(np.argmax(steps[s - 1][3]))
            else:
                k = int(back[k])
    # route reconstruction with connecting arcs
    segments, cur = [], []
    last_arc = None
    for s, (i, *_rest) in enumerate(steps):
        a = int(out[i])
        if status[i] == "restart" or last_arc is None:
            if cur:
                segments.append(cur)
            cur = [a]; last_arc = a
            continue
        if a != last_arc:
            dt = t[i] - t[steps[s - 1][0]]
            path = pc.path_arcs(int(G.arcs[last_arc, 1]), int(G.arcs[a, 0]),
                                max(cfg.v_max * max(dt, 1.0), 2 * float(np.hypot(*(xy[i] - xy[steps[s - 1][0]])))) + cfg.slack_m)
            if path is None:  # should not happen for 'ok' steps; keep segment honest
                segments.append(cur); cur = [a]
            else:
                cur.extend(path); cur.append(a)
            last_arc = a
    if cur:
        segments.append(cur)
    return DecodeResult(obs=np.arange(n), arc=out, status=status, route_segments=segments,
                        n_restarts=n_restarts, n_dijkstra=pc.n_searches)
