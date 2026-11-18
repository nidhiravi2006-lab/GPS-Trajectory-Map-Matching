"""Build proxy observation labels for train + student_test via reference alignment.
Writes data/labels/<partition>/<trip>.npz and results/audit/alignment_summary.csv"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pathsnap.io import list_trips, load_inference_inputs, load_reference_route  # noqa: E402
from pathsnap.graph import build_graph  # noqa: E402
from pathsnap.align import align_trip  # noqa: E402

rows = []
for part in ["train", "student_test"]:
    out = ROOT / "data" / "labels" / part
    out.mkdir(parents=True, exist_ok=True)
    for tid in list_trips(part):
        t0 = time.time()
        T = load_inference_inputs(tid, part)
        route = load_reference_route(tid, part)
        G = build_graph(T.track, T.nodes, T.arcs)
        xy = G.proj.fwd(T.track[:, :2])
        arc, pos, dist = align_trip(G, xy, route)
        np.savez_compressed(out / f"{tid}.npz", label_arc=arc, label_pos=pos, label_dist=dist)
        al = arc >= 0
        mono = bool((np.diff(pos[al]) >= 0).all())
        rows.append(dict(partition=part, trip_id=tid, n_obs=len(arc), n_route=len(route),
                         aligned_frac=al.mean(), dist_median=np.nanmedian(dist), dist_p95=np.nanpercentile(dist, 95) if al.any() else np.nan,
                         frac_aligned_gt25m=float(np.mean(dist[al] > 25)) if al.any() else np.nan,
                         route_pos_covered=len(np.unique(pos[al])) / len(route), monotone=mono,
                         secs=time.time() - t0))
        print(rows[-1], flush=True)
df = pd.DataFrame(rows)
df.to_csv(ROOT / "results" / "audit" / "alignment_summary.csv", index=False)
for part, g in df.groupby("partition"):
    w = (g.aligned_frac * g.n_obs).sum() / g.n_obs.sum()
    print(part, "obs-weighted aligned frac", round(w, 4), "trip-mean", round(g.aligned_frac.mean(), 4),
          "median dist", round(g.dist_median.median(), 2), "trips <80% aligned", (g.aligned_frac < 0.8).sum(),
          "all monotone", g.monotone.all())
