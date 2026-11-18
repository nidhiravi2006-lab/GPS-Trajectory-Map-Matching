"""Figure: trip overview + zoom on one GPS point with its 50 m search circle and candidates."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pathsnap.io import load_inference_inputs, load_reference_route  # noqa: E402
from pathsnap.graph import build_graph  # noqa: E402
from pathsnap.candidates import generate_candidates  # noqa: E402

tid, i0 = "00000001", 300
T = load_inference_inputs(tid, "train"); ref = load_reference_route(tid, "train")
G = build_graph(T.track, T.nodes, T.arcs)
xy = G.proj.fwd(T.track[:, :2])
cand, _ = generate_candidates(G, xy)
fig, ax = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw={"width_ratios": [1, 2]})
# overview
for e in ref:
    ax[0].plot([G.A[e, 0], G.B[e, 0]], [G.A[e, 1], G.B[e, 1]], color="green", lw=2.5, alpha=.6)
ax[0].scatter(xy[:, 0], xy[:, 1], s=1, c="blue")
ax[0].plot(*xy[i0], "r*", ms=14)
ax[0].set(title=f"Trip {tid}: GPS (blue) and reference route (green)", xlabel="x (m)", ylabel="y (m)", aspect="equal")
# zoom
c = xy[i0]; W = 160
win = ((np.minimum(G.A, G.B) <= c + W).all(1)) & ((np.maximum(G.A, G.B) >= c - W).all(1))
for e in np.where(win)[0]:
    ax[1].plot([G.A[e, 0], G.B[e, 0]], [G.A[e, 1], G.B[e, 1]], color="#aaa", lw=1)
cc = cand[cand.obs == i0]
for _, r in cc.iterrows():
    e = int(r.arc)
    ax[1].annotate("", xy=G.B[e], xytext=G.A[e], arrowprops=dict(arrowstyle="->", color="orange", lw=2))
    q = G.A[e] + r.t * (G.B[e] - G.A[e])
    ax[1].plot([c[0], q[0]], [c[1], q[1]], ":", color="orange", lw=1)
ax[1].add_patch(plt.Circle(c, 50, fill=False, ls="--", color="red"))
nb = np.arange(max(0, i0 - 15), min(len(xy), i0 + 16))
ax[1].scatter(xy[nb, 0], xy[nb, 1], s=14, c="blue", zorder=3, label="GPS points i-15 .. i+15")
ax[1].plot(*c, "r*", ms=16, zorder=4, label=f"observation i = {i0}")
ax[1].plot([], [], color="orange", lw=2, label=f"{len(cc)} candidate arcs (directed; dotted = projection)")
ax[1].plot([], [], color="red", ls="--", label="50 m search radius")
ax[1].set(xlim=(c[0] - W, c[0] + W), ylim=(c[1] - W, c[1] + W), aspect="equal",
          title="Candidate generation for one observation (local metres)", xlabel="x (m)", ylabel="y (m)")
ax[1].legend(loc="lower left", fontsize=8)
plt.tight_layout(); plt.savefig(ROOT / "results" / "plots" / "phase1_candidates.png", dpi=130); plt.close()
print(len(cc), cc[["arc", "dist", "t", "rank"]].round(2).to_string())
