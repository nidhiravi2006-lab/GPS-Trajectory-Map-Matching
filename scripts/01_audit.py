"""Stage A: dataset audit over every trip in train and student_test.

Outputs results/audit/trip_audit.csv and results/audit/audit_summary.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pathsnap.io import list_trips, load_inference_inputs, load_reference_route, trip_dir  # noqa: E402
from pathsnap.geo import LocalProjection, haversine_m  # noqa: E402

OUT = ROOT / "results" / "audit"
OUT.mkdir(parents=True, exist_ok=True)

rows = []
for part in ["train", "student_test"]:
    for tid in list_trips(part):
        d = trip_dir(tid, part)
        files = {p.suffix: p.stat().st_size for p in d.iterdir()}
        T = load_inference_inputs(tid, part)
        route = load_reference_route(tid, part)
        tr, nodes, arcs = T.track, T.nodes, T.arcs
        n, m, k = len(tr), len(nodes), len(arcs)
        t = tr[:, 2]
        dt = np.diff(t)
        proj = LocalProjection.for_track(tr)
        xy = proj.fwd(tr[:, :2])
        step = np.hypot(*np.diff(xy, axis=0).T)
        # projection check vs haversine on GPS steps
        hv = haversine_m(tr[:-1, 0], tr[:-1, 1], tr[1:, 0], tr[1:, 1])
        proj_err = float(np.max(np.abs(step - hv))) if n > 1 else 0.0
        # arcs
        arc_valid = bool(((arcs >= 0) & (arcs < m)).all())
        self_loops = int((arcs[:, 0] == arcs[:, 1]).sum())
        pairs = set(map(tuple, arcs.tolist()))
        dup_arcs = k - len(pairs)
        rev = sum((b, a) in pairs for a, b in pairs) / max(len(pairs), 1)
        g = coo_matrix((np.ones(k), (arcs[:, 0], arcs[:, 1])), shape=(m, m))
        ncomp_w, lab_w = connected_components(g, directed=True, connection="weak")
        ncomp_s, lab_s = connected_components(g, directed=True, connection="strong")
        deg = np.bincount(arcs.ravel(), minlength=m)
        isolated = int((deg == 0).sum())
        largest_w = np.bincount(lab_w).max() / m
        largest_s = np.bincount(lab_s).max() / m
        # route
        r_valid = bool(((route >= 0) & (route < k)).all())
        ra = arcs[route]
        cont = ra[:-1, 1] == ra[1:, 0]
        uturn = (ra[:-1, 0] == ra[1:, 1]) & (ra[:-1, 1] == ra[1:, 0])
        nxy = proj.fwd(nodes)
        seglen = np.hypot(*(nxy[arcs[:, 1]] - nxy[arcs[:, 0]]).T)
        route_len = float(seglen[route].sum())
        # nodes of route inside GPS bbox?
        lon_rng = (tr[:, 0].min(), tr[:, 0].max())
        lat_rng = (tr[:, 1].min(), tr[:, 1].max())
        rows.append(dict(
            partition=part, trip_id=tid, files=",".join(sorted(files)),
            track_bytes=files.get(".track", 0), n_obs=n, n_nodes=m, n_arcs=k, n_route=len(route),
            nan_track=int(np.isnan(tr).sum()), nan_nodes=int(np.isnan(nodes).sum()),
            t_start=t[0], t_end=t[-1], t_monotonic=bool((dt > 0).all()), n_dt_le0=int((dt <= 0).sum()),
            dt_median=float(np.median(dt)) if n > 1 else np.nan, frac_dt_1s=float(np.mean(np.isclose(dt, 1))) if n > 1 else np.nan,
            dt_max=float(dt.max()) if n > 1 else np.nan, n_gap_gt5s=int((dt > 5).sum()), n_gap_gt30s=int((dt > 30).sum()),
            n_dup_coords=int((step < 1e-6).sum()), n_stationary_lt0p5m=int((step < 0.5).sum()),
            speed_p99_mps=float(np.percentile(step / np.maximum(dt, 1e-9), 99)) if n > 1 else np.nan,
            max_jump_m=float(step.max()) if n > 1 else np.nan, track_len_m=float(step.sum()),
            lon_min=lon_rng[0], lon_max=lon_rng[1], lat_min=lat_rng[0], lat_max=lat_rng[1],
            coords_plausible=bool((np.abs(tr[:, 0]) <= 180).all() and (np.abs(tr[:, 1]) <= 90).all() and lat_rng[0] > lon_rng[1] * 0 - 90),
            proj_max_err_m=proj_err,
            arcs_valid_ids=arc_valid, self_loops=self_loops, dup_arcs=dup_arcs, frac_arcs_with_reverse=rev,
            weak_components=ncomp_w, largest_weak_frac=largest_w, strong_components=ncomp_s, largest_strong_frac=largest_s,
            isolated_nodes=isolated,
            route_ids_valid=r_valid, route_breaks=int((~cont).sum()), route_uturns=int(uturn.sum()),
            route_unique_arcs=int(len(np.unique(route))), route_repeated_entries=int(len(route) - len(np.unique(route))),
            route_consecutive_dups=int((route[1:] == route[:-1]).sum()), route_len_m=route_len,
            route_to_track_len_ratio=route_len / max(float(step.sum()), 1e-9),
        ))
        print(part, tid, n, m, k, len(route), "breaks", int((~cont).sum()), flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUT / "trip_audit.csv", index=False)

summary = {}
for part, g in df.groupby("partition"):
    summary[part] = dict(
        trips=len(g), obs_total=int(g.n_obs.sum()), obs_min=int(g.n_obs.min()), obs_median=float(g.n_obs.median()), obs_max=int(g.n_obs.max()),
        route_entries_total=int(g.n_route.sum()), nodes_median=float(g.n_nodes.median()), arcs_median=float(g.n_arcs.median()),
        all_files_present=bool((g.files == ".arcs,.nodes,.route,.track").all()),
        nan_values=int(g.nan_track.sum() + g.nan_nodes.sum()), non_monotonic_trips=int((~g.t_monotonic).sum()),
        frac_dt_1s_mean=float(g.frac_dt_1s.mean()), gaps_gt5s=int(g.n_gap_gt5s.sum()), gaps_gt30s=int(g.n_gap_gt30s.sum()),
        max_gap_s=float(g.dt_max.max()), dup_coord_steps=int(g.n_dup_coords.sum()),
        arc_ids_valid=bool(g.arcs_valid_ids.all()), route_ids_valid=bool(g.route_ids_valid.all()),
        trips_with_route_breaks=int((g.route_breaks > 0).sum()), route_breaks_total=int(g.route_breaks.sum()),
        trips_with_repeated_route_arcs=int((g.route_repeated_entries > 0).sum()),
        self_loops=int(g.self_loops.sum()), dup_arcs=int(g.dup_arcs.sum()), frac_arcs_with_reverse_mean=float(g.frac_arcs_with_reverse.mean()),
        isolated_nodes_total=int(g.isolated_nodes.sum()), weak_components_median=float(g.weak_components.median()),
        largest_strong_frac_min=float(g.largest_strong_frac.min()),
        proj_max_err_m=float(g.proj_max_err_m.max()), lon_range=[float(g.lon_min.min()), float(g.lon_max.max())],
        lat_range=[float(g.lat_min.min()), float(g.lat_max.max())],
        route_to_track_len_ratio_median=float(g.route_to_track_len_ratio.median()),
    )
(OUT / "audit_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
