"""Candidate generation + features for train and student_test; attach proxy labels.
Writes data/features/<partition>.parquet and results/audit/candidate_stats.csv"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pathsnap.io import list_trips, load_inference_inputs  # noqa: E402
from pathsnap.graph import build_graph  # noqa: E402
from pathsnap.candidates import generate_candidates  # noqa: E402
from pathsnap.features import build_features  # noqa: E402

(ROOT / "data" / "features").mkdir(parents=True, exist_ok=True)
stats = []
for part in ["train", "student_test"]:
    frames = []
    for tid in list_trips(part):
        t0 = time.time()
        T = load_inference_inputs(tid, part)
        G = build_graph(T.track, T.nodes, T.arcs)
        xy = G.proj.fwd(T.track[:, :2])
        cand, radius_used = generate_candidates(G, xy)
        f = build_features(G, xy, T.track[:, 2], cand)
        lab = np.load(ROOT / "data" / "labels" / part / f"{tid}.npz")
        la = lab["label_arc"]
        la_c = np.where(la >= 0, G.canon[np.maximum(la, 0)], -1)
        f["label_arc"] = la_c[f.obs.values]
        f["y"] = (f.arc.values == f.label_arc.values).astype(np.int8)
        f["trip_id"] = tid
        f["partition"] = part
        frames.append(f)
        n = len(xy)
        aligned = la_c >= 0
        hit = np.zeros(n, bool)
        hit[f.obs.values[f.y.values == 1]] = True
        has_c = ~np.isnan(radius_used)
        stats.append(dict(partition=part, trip_id=tid, n_obs=n, n_aligned=int(aligned.sum()),
                          no_candidates=int((~has_c).sum()), fallback_100=int((radius_used == 100).sum()),
                          fallback_200=int((radius_used == 200).sum()), mean_cands=float(f.groupby("obs").size().mean()),
                          cand_miss=int((aligned & ~hit).sum()), cand_miss_rate=float((aligned & ~hit).sum() / max(aligned.sum(), 1)),
                          secs=time.time() - t0))
        print(stats[-1], flush=True)
    df = pd.concat(frames, ignore_index=True)
    for c in df.select_dtypes("float64").columns:
        df[c] = df[c].astype(np.float32)
    df.to_parquet(ROOT / "data" / "features" / f"{part}.parquet", index=False)
s = pd.DataFrame(stats)
s.to_csv(ROOT / "results" / "audit" / "candidate_stats.csv", index=False)
for part, g in s.groupby("partition"):
    print(part, "obs", g.n_obs.sum(), "aligned", g.n_aligned.sum(), "no-cand obs", g.no_candidates.sum(),
          "fallback100", g.fallback_100.sum(), "fallback200", g.fallback_200.sum(),
          "cand-miss rate (aligned obs)", round(g.cand_miss.sum() / g.n_aligned.sum(), 4), "mean cands", round(g.mean_cands.mean(), 2))
