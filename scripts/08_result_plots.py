"""Result figures + prediction maps from saved experiment outputs (no new training).
Outputs results/plots/*.png, results/maps/pred_*.html"""
import json
import sys
from pathlib import Path

import folium
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pathsnap.io import load_inference_inputs, load_reference_route  # noqa: E402
from pathsnap.inference import Predictor, segments_to_lonlat  # noqa: E402

P = ROOT / "results" / "plots"; M = ROOT / "results" / "maps"
R = ROOT / "results"
cmp_ = pd.read_csv(R / "models" / "model_comparison.csv")
folds = pd.read_csv(R / "models" / "cv_folds.csv")
order = ["logreg", "gnb", "dtree", "rf", "hgb"]
order = [m for m in order if m in set(cmp_.model)]
cmp_ = cmp_.set_index("model").loc[order]
labels = {"logreg": "LogReg", "gnb": "GaussianNB", "dtree": "DecisionTree", "rf": "RandomForest", "hgb": "HistGB"}
names = [labels[m] for m in order]
x = np.arange(len(order))

fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
ax[0].bar(x, cmp_.cv_macro_f1_mean, yerr=cmp_.cv_macro_f1_std, capsize=4, color="tab:blue")
ax[0].set(title="5-fold grouped CV: candidate macro F1 (mean ± sd)", xticks=x, xticklabels=names, ylim=(0.75, 0.95))
w = 0.38
ax[1].bar(x - w / 2, cmp_.test_top1, w, label="Obs Top-1 (proxy)")
ax[1].bar(x + w / 2, cmp_.test_cand_macro_f1, w, label="Candidate macro F1")
ax[1].set(title="Student-test (classifier only)", xticks=x, xticklabels=names, ylim=(0.75, 0.95)); ax[1].legend(loc="lower right")
ax[2].bar(x, cmp_.test_log_loss, color="tab:red")
ax[2].set(title="Student-test log loss (lower is better)", xticks=x, xticklabels=names)
for a_ in ax:
    a_.tick_params(axis="x", rotation=20)
plt.tight_layout(); plt.savefig(P / "model_comparison.png", dpi=130); plt.close()

fig, ax = plt.subplots(figsize=(7, 4))
piv = folds.pivot(index="fold", columns="model", values="top1")[order]
for m in order:
    ax.plot(piv.index, piv[m], marker="o", label=labels[m])
ax.set(title="Observation Top-1 per CV fold (trip-grouped)", xlabel="fold", ylabel="Top-1 (proxy labels)"); ax.legend()
plt.tight_layout(); plt.savefig(P / "cv_top1_per_fold.png", dpi=130); plt.close()

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(x, cmp_.infer_ms_per_1k_obs, color="tab:gray"); ax.set_yscale("log")
ax.set(title="Classifier inference time (ms per 1,000 observations, log scale)", xticks=x, xticklabels=names)
plt.tight_layout(); plt.savefig(P / "inference_time.png", dpi=130); plt.close()

# confusion matrices (candidate level, student_test, threshold 0.5)
fig, ax = plt.subplots(1, len(order), figsize=(4 * len(order), 3.6))
for i, m in enumerate(order):
    d = pd.read_parquet(R / "models" / f"test_probs_{m}.parquet")
    d = d[d.label_arc >= 0]
    cm = confusion_matrix(d.y, d.p >= 0.5, normalize="true")
    ConfusionMatrixDisplay(cm, display_labels=["wrong seg", "correct seg"]).plot(ax=ax[i], colorbar=False, values_format=".2f")
    ax[i].set_title(labels[m])
plt.tight_layout(); plt.savefig(P / "confusion_matrices.png", dpi=130); plt.close()

# HGB epoch-wise history (only model with a training history)
for hf in sorted((R / "models").glob("history_*.json")):
    h = json.loads(hf.read_text())
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(h["train_loss"], label="train (log loss)"); ax.plot(h["val_loss"], label="internal 10% validation (log loss)")
    ax.set(title=f"{hf.stem.replace('history_', '')}: boosting iterations", xlabel="iteration", ylabel="loss"); ax.legend()
    plt.tight_layout(); plt.savefig(P / f"{hf.stem}.png", dpi=130); plt.close()

# tuning
tr = R / "tuning" / "optuna_trials.csv"
if tr.exists():
    t = pd.read_csv(tr)
    t = t[t.state == "COMPLETE"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t.number, t.value, "o", label="trial CV Top-1")
    ax.plot(t.number, t.value.cummax(), "-", label="best so far")
    ax.axhline(t.value.iloc[0], ls="--", c="gray", label="trial 0 = untuned config")
    ax.set(title="Optuna TPE: grouped-CV Top-1 per trial", xlabel="trial", ylabel="CV Top-1"); ax.legend()
    plt.tight_layout(); plt.savefig(P / "optuna_history.png", dpi=130); plt.close()

# classifier vs HMM
hv = R / "hmm" / "student_test_clf_vs_hmm.csv"
if hv.exists():
    h = pd.read_csv(hv, dtype={"trip_id": str})
    xx = np.arange(len(h))
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.2))
    ax[0].bar(xx - .2, h.clf_top1, .4, label="classifier only"); ax[0].bar(xx + .2, h.hmm_top1, .4, label="classifier + HMM")
    ax[0].set(title="Student-test Top-1 per trip (proxy labels)", xticks=xx, xticklabels=h.trip_id, ylim=(0.6, 1)); ax[0].legend(loc="lower right")
    ax[1].bar(xx - .2, h.clf_route_f1, .4, label="classifier only"); ax[1].bar(xx + .2, h.hmm_route_f1, .4, label="classifier + HMM")
    ax[1].set(title="Student-test route F1 per trip (vs reference route)", xticks=xx, xticklabels=h.trip_id, ylim=(0.6, 1)); ax[1].legend(loc="lower right")
    for a_ in ax:
        a_.tick_params(axis="x", rotation=45)
    plt.tight_layout(); plt.savefig(P / "clf_vs_hmm.png", dpi=130); plt.close()

# prediction maps (student_test, development/report: reference overlay allowed here)
pred = Predictor(ROOT / "artifacts")
for tid in ["00000009", "00000007"]:
    T = load_inference_inputs(tid, "student_test"); ref = load_reference_route(tid, "student_test")
    out = pred.predict(T)
    G = out["G"]
    tr_ = T.track
    fm = folium.Map(tiles="OpenStreetMap")
    fm.fit_bounds([[tr_[:, 1].min(), tr_[:, 0].min()], [tr_[:, 1].max(), tr_[:, 0].max()]])
    rl = folium.FeatureGroup(name="Reference route (green)")
    for line in segments_to_lonlat(G, [list(ref)]):
        folium.PolyLine(line, color="green", weight=8, opacity=.5).add_to(rl)
    rl.add_to(fm)
    cl = folium.FeatureGroup(name="Classifier-only matched arcs (orange)", show=False)
    seq = out["clf_arc"][out["clf_arc"] >= 0]; seq = seq[np.r_[True, seq[1:] != seq[:-1]]]
    for line in segments_to_lonlat(G, [[int(a)] for a in seq]):
        folium.PolyLine(line, color="orange", weight=3).add_to(cl)
    cl.add_to(fm)
    hl = folium.FeatureGroup(name="HMM/Viterbi route (red)")
    for line in segments_to_lonlat(G, out["route_segments"]):
        folium.PolyLine(line, color="red", weight=3).add_to(hl)
    hl.add_to(fm)
    gl = folium.FeatureGroup(name="Raw GPS (blue)")
    for lo, la, _ in tr_[::max(1, len(tr_) // 1500)]:
        folium.CircleMarker([la, lo], radius=2, color="blue", fill=True, weight=0, fill_opacity=.7).add_to(gl)
    gl.add_to(fm)
    folium.LayerControl(collapsed=False).add_to(fm)
    fm.save(M / f"pred_student_test_{tid}.html")
print("saved result plots + prediction maps")
