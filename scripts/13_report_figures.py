"""Report figures: static route comparison (GPS / reference / classifier-only / HMM) and tuned-HGB training curve."""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pathsnap.io import load_inference_inputs, load_reference_route  # noqa: E402
from pathsnap.inference import Predictor  # noqa: E402

P = ROOT / "results" / "plots"
pred = Predictor(ROOT / "artifacts")


def draw(ax, G, arcs, **kw):
    first = True
    for e in arcs:
        ax.plot([G.nodes_ll[G.arcs[e, 0], 0], G.nodes_ll[G.arcs[e, 1], 0]],
                [G.nodes_ll[G.arcs[e, 0], 1], G.nodes_ll[G.arcs[e, 1], 1]], label=kw.pop("label", None) if first else None, **kw)
        first = False


for tid in ["00000009", "00000007"]:
    T = load_inference_inputs(tid, "student_test"); ref = load_reference_route(tid, "student_test")
    o = pred.predict(T); G = o["G"]
    clf = o["clf_arc"][o["clf_arc"] >= 0]; clf = clf[np.r_[True, clf[1:] != clf[:-1]]]
    hmm = [a for s in o["route_segments"] for a in s]
    fig, ax = plt.subplots(1, 2, figsize=(15, 7.5))
    for k, a in enumerate(ax):
        draw(a, G, ref, color="green", lw=7, alpha=.35, label="reference route")
        draw(a, G, clf, color="orange", lw=2.2, label="classifier-only matched arcs")
        draw(a, G, hmm, color="red", lw=1.4, label="HMM/Viterbi route")
        a.scatter(T.track[:, 0], T.track[:, 1], s=3, c="blue", zorder=5, label="raw GPS")
        a.set_aspect(1 / np.cos(np.deg2rad(T.track[:, 1].mean())))
        a.set(xlabel="longitude", ylabel="latitude"); a.ticklabel_format(useOffset=False, style="plain")
    ax[0].set_title(f"Student-test trip {tid}: full trip")
    # zoom: area with most classifier-vs-HMM disagreement
    dis = np.where(o["clf_arc"] != o["hmm_arc"])[0]
    c = T.track[dis[len(dis) // 2], :2] if len(dis) else T.track[len(T.track) // 2, :2]
    w = 0.0025
    ax[1].set_xlim(c[0] - w / np.cos(np.deg2rad(c[1])), c[0] + w / np.cos(np.deg2rad(c[1]))); ax[1].set_ylim(c[1] - w, c[1] + w)
    ax[1].set_title("Zoom on a stretch where the HMM changed the classifier's choices")
    ax[0].legend(loc="best", fontsize=8)
    plt.tight_layout(); plt.savefig(P / f"report_route_{tid}.png", dpi=120); plt.close()

# tuned HGB iteration history (train vs internal validation log loss)
meta = json.loads((ROOT / "artifacts" / "final_model.json").read_text())
m = joblib.load(ROOT / "artifacts" / meta["model_file"])
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(-m.train_score_, label="train log loss"); ax.plot(-m.validation_score_, label="internal 10% validation log loss")
ax.set(title=f"Tuned HistGradientBoosting: {m.n_iter_} boosting iterations", xlabel="iteration", ylabel="log loss"); ax.legend()
plt.tight_layout(); plt.savefig(P / "history_hgb_tuned.png", dpi=130); plt.close()
print("ok", m.n_iter_, round(-m.train_score_[-1], 4), round(-m.validation_score_[-1], 4))
