"""EDA figures + Folium maps (development/report only; may overlay reference routes).
Outputs results/plots/*.png and results/maps/*.html"""
import json
import sys
from pathlib import Path

import folium
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pathsnap.io import load_inference_inputs, load_reference_route  # noqa: E402
from pathsnap.graph import build_graph  # noqa: E402

P = ROOT / "results" / "plots"; P.mkdir(parents=True, exist_ok=True)
M = ROOT / "results" / "maps"; M.mkdir(parents=True, exist_ok=True)
a = pd.read_csv(ROOT / "results" / "audit" / "trip_audit.csv", dtype={"trip_id": str})
al = pd.read_csv(ROOT / "results" / "audit" / "alignment_summary.csv", dtype={"trip_id": str})
cs = pd.read_csv(ROOT / "results" / "audit" / "candidate_stats.csv", dtype={"trip_id": str})

# 1. observations per trip
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for part, c in [("train", "tab:blue"), ("student_test", "tab:orange")]:
    g = a[a.partition == part]
    ax[0].hist(g.n_obs, bins=30, alpha=.7, label=f"{part} ({len(g)} trips)", color=c)
    ax[1].hist(np.log10(g.n_arcs), bins=30, alpha=.7, label=part, color=c)
    ax[2].hist(g.frac_dt_1s, bins=20, alpha=.7, label=part, color=c)
ax[0].set(title="GPS observations per trip", xlabel="observations", ylabel="trips"); ax[0].legend()
ax[1].set(title="Road-network size (log10 arcs)", xlabel="log10(arcs)"); ax[1].legend()
ax[2].set(title="Share of 1-second sampling steps", xlabel="fraction of steps with dt = 1 s"); ax[2].legend()
plt.tight_layout(); plt.savefig(P / "eda_trip_distributions.png", dpi=130); plt.close()

# 2. time gaps (train + student_test, pooled)
dts = []
for _, r in a.iterrows():
    T = load_inference_inputs(r.trip_id, r.partition)
    dts.append(np.diff(T.track[:, 2]))
dts = np.concatenate(dts)
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(np.clip(dts, 0, 60), bins=60, log=True)
ax.set(title=f"Sampling interval (train + student_test, n={len(dts):,}; clipped at 60 s)", xlabel="dt (s)", ylabel="count (log)")
plt.tight_layout(); plt.savefig(P / "eda_dt_hist.png", dpi=130); plt.close()

# 3. data-quality table (missing values etc.)
q = a.groupby("partition").agg(trips=("trip_id", "size"), obs=("n_obs", "sum"), nan_track=("nan_track", "sum"),
                               nan_nodes=("nan_nodes", "sum"), non_monotonic=("t_monotonic", lambda s: int((~s).sum())),
                               gaps_gt30s=("n_gap_gt30s", "sum"), max_gap_s=("dt_max", "max"),
                               route_breaks=("route_breaks", "sum"), dup_arcs=("dup_arcs", "sum"),
                               isolated_nodes=("isolated_nodes", "sum"))
q.to_csv(ROOT / "results" / "audit" / "data_quality_table.csv")

# 4. trip locations
fig, ax = plt.subplots(figsize=(10, 5))
for part, c in [("train", "tab:blue"), ("student_test", "tab:orange")]:
    g = a[a.partition == part]
    ax.scatter((g.lon_min + g.lon_max) / 2, (g.lat_min + g.lat_max) / 2, s=18, c=c, label=part)
ax.set(title="Trip centroids (lon/lat) — trips are spread worldwide", xlabel="longitude", ylabel="latitude"); ax.legend()
plt.tight_layout(); plt.savefig(P / "eda_trip_locations.png", dpi=130); plt.close()

# 5. alignment / candidate quality
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].hist(al.aligned_frac, bins=25); ax[0].set(title="Proxy-label coverage per trip", xlabel="fraction of observations aligned to reference", ylabel="trips")
ax[1].hist(cs.cand_miss_rate * 100, bins=25); ax[1].set(title="Candidate miss rate per trip", xlabel="% aligned obs whose proxy arc is not a candidate")
plt.tight_layout(); plt.savefig(P / "eda_alignment_candidates.png", dpi=130); plt.close()

# 6. Folium maps: raw GPS + local road network + reference route (dev/report only)
def trip_map(tid, part, fname):
    T = load_inference_inputs(tid, part); ref = load_reference_route(tid, part)
    G = build_graph(T.track, T.nodes, T.arcs)
    tr = T.track
    lat0, lat1, lon0, lon1 = tr[:, 1].min(), tr[:, 1].max(), tr[:, 0].min(), tr[:, 0].max()
    fm = folium.Map(tiles="OpenStreetMap")
    fm.fit_bounds([[lat0, lon0], [lat1, lon1]])
    net = folium.FeatureGroup(name="Road network (grey)", show=True)
    pad = 0.002
    A, B = G.nodes_ll[G.arcs[:, 0]], G.nodes_ll[G.arcs[:, 1]]
    inside = ((A[:, 0] > lon0 - pad) & (A[:, 0] < lon1 + pad) & (A[:, 1] > lat0 - pad) & (A[:, 1] < lat1 + pad))
    for e in np.where(inside & (G.canon == np.arange(G.n_arcs)))[0][:6000]:
        folium.PolyLine([[A[e, 1], A[e, 0]], [B[e, 1], B[e, 0]]], color="#888", weight=1, opacity=.6).add_to(net)
    net.add_to(fm)
    rl = folium.FeatureGroup(name="Reference route (green)")
    pts = [[G.nodes_ll[G.arcs[ref[0], 0], 1], G.nodes_ll[G.arcs[ref[0], 0], 0]]]
    for e in ref:
        pts.append([G.nodes_ll[G.arcs[e, 1], 1], G.nodes_ll[G.arcs[e, 1], 0]])
    folium.PolyLine(pts, color="green", weight=5, opacity=.7).add_to(rl); rl.add_to(fm)
    gl = folium.FeatureGroup(name="Raw GPS (blue)")
    step = max(1, len(tr) // 1500)
    for lo, la, _ in tr[::step]:
        folium.CircleMarker([la, lo], radius=2, color="blue", fill=True, weight=0, fill_opacity=.7).add_to(gl)
    gl.add_to(fm)
    folium.LayerControl(collapsed=False).add_to(fm)
    fm.save(M / fname)


trip_map("00000001", "train", "eda_train_00000001.html")
trip_map("00000009", "student_test", "eda_student_test_00000009.html")
print(q.to_string())
print("saved plots + maps")
