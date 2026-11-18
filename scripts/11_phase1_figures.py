"""Phase-1 figures: feature distributions (correct vs incorrect candidates, train),
permutation importance of the final model (student_test), static network/GPS plot.
Outputs results/plots/phase1_*.png and results/models/permutation_importance.csv"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pathsnap.features import FEATURES, model_input  # noqa: E402
from pathsnap.io import load_inference_inputs, load_reference_route  # noqa: E402
from pathsnap.graph import build_graph  # noqa: E402

P = ROOT / "results" / "plots"
tr = pd.read_parquet(ROOT / "data" / "features" / "train.parquet")
tr = tr[tr.label_arc >= 0].sample(300_000, random_state=42)

# 1. distributions of key features, correct vs incorrect candidates (train partition)
feats = [("dist", "distance to segment (m)", (0, 60)), ("abs_hd_deg", "heading difference (deg)", (0, 180)),
         ("d_ctx_mean", "mean neighbour distance (m)", (0, 80)), ("prog_ratio", "along-arc progress / GPS displacement", (-1.5, 1.5)),
         ("dist_minus_min", "distance minus nearest candidate (m)", (0, 60)), ("rank", "distance rank", (0, 11))]
fig, ax = plt.subplots(2, 3, figsize=(15, 7.5))
for a, (f, lab, rng) in zip(ax.ravel(), feats):
    for y, c, n in [(0, "tab:red", "incorrect candidate"), (1, "tab:green", "correct candidate")]:
        v = tr.loc[tr.y == y, f].clip(*rng)
        a.hist(v, bins=40, range=rng, density=True, alpha=.55, color=c, label=n)
    a.set(title=lab, xlabel=f); a.legend(fontsize=8)
fig.suptitle("Train partition: feature distributions for correct vs incorrect candidates (300k-row sample)")
plt.tight_layout(); plt.savefig(P / "phase1_feature_distributions.png", dpi=130); plt.close()

# 2. permutation importance (final model, student_test, candidate-level log loss)
meta = json.loads((ROOT / "artifacts" / "final_model.json").read_text())
model = joblib.load(ROOT / "artifacts" / meta["model_file"])
te = pd.read_parquet(ROOT / "data" / "features" / "student_test.parquet")
te = te[te.label_arc >= 0]
X = model_input(te); y = te.y.values
pi = permutation_importance(model, X, y, scoring="neg_log_loss", n_repeats=3, random_state=42, n_jobs=1)
imp = pd.DataFrame({"feature": FEATURES, "importance_mean": pi.importances_mean, "importance_std": pi.importances_std}).sort_values("importance_mean")
imp.to_csv(ROOT / "results" / "models" / "permutation_importance.csv", index=False)
fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(imp.feature, imp.importance_mean, xerr=imp.importance_std, color="tab:blue")
ax.set(title="Permutation importance (final HistGB, student_test)\nincrease in log loss when the feature is shuffled", xlabel="Δ log loss")
plt.tight_layout(); plt.savefig(P / "phase1_permutation_importance.png", dpi=130); plt.close()

# 3. static view of one trip: road network, GPS, reference route (train trip 00000001)
tid = "00000001"
T = load_inference_inputs(tid, "train"); ref = load_reference_route(tid, "train")
G = build_graph(T.track, T.nodes, T.arcs)
xy = G.proj.fwd(T.track[:, :2])
lo, hi = xy.min(0) - 300, xy.max(0) + 300
m = ((G.A >= lo) & (G.A <= hi)).all(1) & (G.canon == np.arange(G.n_arcs))
fig, ax = plt.subplots(figsize=(8, 8))
for e in np.where(m)[0]:
    ax.plot([G.A[e, 0], G.B[e, 0]], [G.A[e, 1], G.B[e, 1]], color="#bbb", lw=.6, zorder=1)
for e in ref:
    ax.plot([G.A[e, 0], G.B[e, 0]], [G.A[e, 1], G.B[e, 1]], color="green", lw=3, alpha=.6, zorder=2)
ax.scatter(xy[:, 0], xy[:, 1], s=3, c="blue", zorder=3)
ax.plot([], [], color="#bbb", label="road network (arcs)"); ax.plot([], [], color="green", lw=3, label="reference route")
ax.scatter([], [], c="blue", s=8, label="GPS observations")
ax.set(title=f"Train trip {tid} in its local metric projection (metres)", xlabel="x (m, east)", ylabel="y (m, north)", aspect="equal")
ax.legend(loc="best")
plt.tight_layout(); plt.savefig(P / "phase1_trip_network.png", dpi=130); plt.close()
print(imp.sort_values("importance_mean", ascending=False).round(4).to_string())
