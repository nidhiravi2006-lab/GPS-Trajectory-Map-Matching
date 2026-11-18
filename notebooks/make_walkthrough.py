"""Generates notebooks/PathSnap_walkthrough.ipynb (run once; then execute the notebook)."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s))


def code(s):
    C.append(nbf.v4.new_code_cell(s))


md("""# PathSnap: end-to-end walkthrough
**Data processing, feature extraction, feature engineering, candidate table and model training**

Every cell runs the project's real code from `src/pathsnap/` on the real dataset in `data/raw/`.
Run top to bottom with **Run All** (about 2–3 minutes on a laptop).

| Section | What it shows | Code |
|---|---|---|
| A | Raw files and how they relate | `io.py` |
| B | Data-quality checks | `scripts/01_audit.py` |
| C | Preprocessing: metric projection and road graph | `geo.py`, `graph.py` |
| D | Proxy labels from the `.route` sequence | `align.py` |
| E | **Candidate generation and the candidate table** | `candidates.py` |
| F | **Feature engineering (24 features)** | `features.py` |
| G | Training dataset and trip-grouped folds | `scripts/03_build_dataset.py`, `expdata.py` |
| H | **Model training**: 5 models (live, on a subset) | `models.py`, `scripts/04_train_models.py` |
| I | Full experiment results (saved outputs of the full runs) | `results/` |
| J | Final model: end-to-end prediction on one trip | `inference.py`, `hmm.py` |""")

code("""import sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40); pd.set_option("display.precision", 3)

from pathsnap.io import list_trips, load_inference_inputs, load_reference_route, DATA_ROOT
from pathsnap.geo import LocalProjection, haversine_m
from pathsnap.graph import build_graph
from pathsnap.align import align_trip
from pathsnap.candidates import generate_candidates
from pathsnap.features import build_features, FEATURES, model_input
print("project root:", ROOT)
print("data root   :", DATA_ROOT)
for part in ["train", "student_test", "evaluator_test"]:
    print(f"{part:15s}: {len(list_trips(part))} trips")""")

md("""## A. Raw data files
Each trip folder holds four whitespace-separated files without headers. We name the columns after verifying them.""")
code("""TID, PART = "00000001", "train"
d = DATA_ROOT / PART / TID
track = pd.read_csv(d / f"{TID}.track", sep=r"\\s+", header=None, names=["lon", "lat", "t"])
nodes = pd.read_csv(d / f"{TID}.nodes", sep=r"\\s+", header=None, names=["lon", "lat"]).rename_axis("node_id")
arcs  = pd.read_csv(d / f"{TID}.arcs",  sep=r"\\s+", header=None, names=["from_node", "to_node"]).rename_axis("arc_id")
route = pd.read_csv(d / f"{TID}.route", sep=r"\\s+", header=None, names=["arc_id"]).rename_axis("route_pos")
for name, df in [(".track (GPS)", track), (".nodes", nodes), (".arcs", arcs), (".route", route)]:
    print(f"{name:13s} rows={len(df):>7,}  columns={list(df.columns)}")
display(track.head(), nodes.head(3), arcs.head(3), route.head(3))""")
md("""**Key point:** this trip has **1,315 GPS points but only 525 route entries**, so `.route` is *not* one label per GPS point and the two files can't be paired row by row.
Section D shows how we turn the route into per-point labels.""")

md("## B. Data-quality checks for this trip (the same checks run over all 90 trips in `scripts/01_audit.py`)")
code("""dt = np.diff(track.t.values)
ra = arcs.values[route.arc_id.values]
checks = {
    "NaN values": int(track.isna().sum().sum() + nodes.isna().sum().sum()),
    "timestamps strictly increasing": bool((dt > 0).all()),
    "share of 1-second steps": round(float(np.mean(dt == 1)), 3),
    "gaps > 30 s": int((dt > 30).sum()),
    "arc node ids valid": bool(((arcs.values >= 0) & (arcs.values < len(nodes))).all()),
    "route arc ids valid": bool(((route.arc_id >= 0) & (route.arc_id < len(arcs))).all()),
    "route discontinuities": int((ra[:-1, 1] != ra[1:, 0]).sum()),
    "duplicate (from,to) arcs": int(arcs.duplicated().sum()),
}
display(pd.Series(checks, name="value").to_frame())
audit = pd.read_csv(ROOT / "results/audit/trip_audit.csv", dtype={"trip_id": str})
print("Full audit over all trips (results/audit/trip_audit.csv):")
display(audit.groupby("partition").agg(trips=("trip_id", "size"), obs=("n_obs", "sum"), gaps_gt30s=("n_gap_gt30s", "sum"),
        max_gap_s=("dt_max", "max"), route_breaks=("route_breaks", "sum"), nan=("nan_track", "sum")))""")

md("""## C. Preprocessing
**C1. Metric projection.** Lon/lat are angles, and trips are spread worldwide, so every trip gets its **own** local projection centred on its GPS points: x = R·Δlon·cos(lat₀), y = R·Δlat, in metres.""")
code("""T = load_inference_inputs(TID, PART)      # inference loader: never opens .route
G = build_graph(T.track, T.nodes, T.arcs)
xy = G.proj.fwd(T.track[:, :2]); t = T.track[:, 2]
step_proj = np.hypot(*np.diff(xy, axis=0).T)
step_hav = haversine_m(T.track[:-1, 0], T.track[:-1, 1], T.track[1:, 0], T.track[1:, 1])
print(f"projection centre: lon0={G.proj.lon0:.5f}, lat0={G.proj.lat0:.5f}")
print(f"max |projected - haversine| step error: {np.abs(step_proj - step_hav).max():.3f} m over {len(step_proj)} steps")
display(pd.DataFrame({"lon": T.track[:5, 0], "lat": T.track[:5, 1], "x_m": xy[:5, 0], "y_m": xy[:5, 1], "t": t[:5]}))""")
md("**C2. Directed road graph.** Each arc gets its length, bearing and node degrees; identical (from, to) duplicates map to one *canonical* arc id. Original ids are kept.")
code("""arc_tab = pd.DataFrame({"from_node": G.arcs[:, 0], "to_node": G.arcs[:, 1], "length_m": G.length,
                        "bearing_deg": np.rad2deg(G.bearing) % 360, "has_reverse_twin": G.has_reverse,
                        "canonical_arc": G.canon}).rename_axis("arc_id")
display(arc_tab.head(8))
print(f"arcs={G.n_arcs:,}  nodes={G.n_nodes:,}  two-way share={G.has_reverse.mean():.1%}  "
      f"duplicates merged={(G.canon != np.arange(G.n_arcs)).sum()}  KD-tree points={G.tree.n:,}")""")

md("""## D. Proxy labels: aligning the route sequence to GPS points (training/evaluation only)
Order-aware dynamic programming over **route positions**: each point is assigned the route position j that minimises
distance²/(2·10²) + |Δ along-route − Δ GPS path| / 20, with **j never decreasing**. Points with no route arc within 50 m stay *unaligned* (−1).""")
code("""ref = load_reference_route(TID, PART)
label_arc, label_pos, label_dist = align_trip(G, xy, ref)
lab = pd.DataFrame({"obs": np.arange(len(t)), "t": t, "x_m": xy[:, 0], "y_m": xy[:, 1],
                    "route_pos": label_pos, "label_arc": label_arc, "dist_to_label_arc_m": label_dist})
display(lab.iloc[298:306])
print(f"aligned: {np.mean(label_arc >= 0):.1%} of points | route order preserved: {(np.diff(label_pos[label_pos >= 0]) >= 0).all()} | "
      f"median distance {np.nanmedian(label_dist):.1f} m | route positions used: {len(np.unique(label_pos[label_pos >= 0]))}/{len(ref)}")""")

md("""## E. Feature extraction 1: candidate generation and **the candidate table**
For each GPS point: find arcs within **50 m** (falling back to 100 m and then 200 m), project the point onto each segment for exact distance and position *t*, merge duplicate arcs, and keep the **12 nearest**.
One row = one (GPS point, candidate arc) pair. `is_correct` is attached from the proxy label for training only; the predictor never sees it.""")
code("""t0 = time.time()
cand, radius_used = generate_candidates(G, xy)
print(f"candidate generation: {time.time() - t0:.2f} s for {len(t):,} points -> {len(cand):,} candidate rows")
la_c = np.where(label_arc >= 0, G.canon[np.maximum(label_arc, 0)], -1)
cand["is_correct"] = (cand.arc.values == la_c[cand.obs.values]).astype(int)
cand_table = cand.rename(columns={"arc": "candidate_arc_id", "dist": "dist_m", "t": "pos_on_arc_t"})
cand_table["from_node"] = G.arcs[cand_table.candidate_arc_id, 0]; cand_table["to_node"] = G.arcs[cand_table.candidate_arc_id, 1]
cols = ["obs", "rank", "candidate_arc_id", "from_node", "to_node", "dist_m", "pos_on_arc_t", "n_cand", "radius", "is_correct"]
print("Candidate table for GPS observations 300 and 301:")
display(cand_table[cand_table.obs.isin([300, 301])][cols])""")
code("""per_obs = cand.groupby("obs")
aligned = la_c >= 0
hit = np.zeros(len(t), bool); hit[cand.obs[cand.is_correct == 1]] = True
display(pd.Series({
    "points": len(t), "candidate rows": len(cand), "mean candidates / point": round(per_obs.size().mean(), 2),
    "points needing 100 m fallback": int((radius_used == 100).sum()), "points needing 200 m fallback": int((radius_used == 200).sum()),
    "points with no candidate": int(np.isnan(radius_used).sum()),
    "candidate miss rate (label arc not among candidates)": f"{(aligned & ~hit).sum() / aligned.sum():.2%}",
    "nearest candidate is correct": f"{(cand[(cand['rank'] == 0)].is_correct.mean()):.1%}",
}, name="value").to_frame())
out = ROOT / "results/demo"; out.mkdir(parents=True, exist_ok=True)
cand_table[cols].to_csv(out / f"candidate_table_{TID}.csv", index=False)
print("saved full candidate table ->", out / f"candidate_table_{TID}.csv")""")
code("""i0 = 300; c = xy[i0]; W = 120
fig, ax = plt.subplots(figsize=(7, 7))
win = ((np.minimum(G.A, G.B) <= c + W).all(1)) & ((np.maximum(G.A, G.B) >= c - W).all(1))
for e in np.where(win)[0]:
    ax.plot([G.A[e, 0], G.B[e, 0]], [G.A[e, 1], G.B[e, 1]], color="#bbb", lw=1)
for _, r in cand[cand.obs == i0].iterrows():
    e = int(r.arc); col = "green" if r.is_correct else "orange"
    ax.annotate("", xy=G.B[e], xytext=G.A[e], arrowprops=dict(arrowstyle="->", color=col, lw=2.2 if r.is_correct else 1.5))
ax.add_patch(plt.Circle(c, 50, fill=False, ls="--", color="red"))
nb_ = np.arange(i0 - 10, i0 + 11); ax.scatter(*xy[nb_].T, s=12, c="blue"); ax.plot(*c, "r*", ms=15)
ax.set(xlim=(c[0] - W, c[0] + W), ylim=(c[1] - W, c[1] + W), aspect="equal",
       title=f"Obs {i0}: 50 m radius, candidates (orange), correct one (green)", xlabel="x (m)", ylabel="y (m)")
plt.show()""")

md("""## F. Feature engineering: 24 features per candidate row
Groups: **distance** (dist, rank, relative distance), **geometry** (position t, overshoot, length), **direction** (heading vs arc bearing),
**kinematics** (speed, time gaps), **graph** (node degrees, two-way flag), **temporal context** (neighbours' distance to the same arc, along-arc progress).
No raw arc or node ids are used as features.""")
code("""t0 = time.time()
feat = build_features(G, xy, t, cand.drop(columns=["is_correct"]))
feat["is_correct"] = cand.is_correct.values
print(f"feature engineering: {time.time() - t0:.2f} s -> table {feat.shape[0]:,} rows x {len(FEATURES)} features")
groups = {"distance": ["dist", "rank", "dist_minus_min", "dist_ratio_min", "n_cand", "radius"],
          "geometry": ["t", "overshoot_m", "seg_len"], "direction": ["heading_valid", "cos_hd", "abs_hd_deg"],
          "kinematics": ["speed_mps", "dt_prev", "dt_next", "disp_c"], "graph": ["out_deg_to", "in_deg_from", "has_reverse"],
          "temporal context": ["d_prev", "d_next", "d_ctx_mean", "prog_m", "prog_ratio"]}
assert sum(groups.values(), []) == FEATURES
print("Feature table for observation 300 (one row per candidate):")
display(feat[feat.obs == 300][["obs", "arc"] + FEATURES + ["is_correct"]].set_index(["obs", "arc"]))""")
code("""print("Mean feature value: correct vs incorrect candidates (this trip)")
display(feat.groupby("is_correct")[["dist", "rank", "abs_hd_deg", "cos_hd", "d_ctx_mean", "prog_m", "overshoot_m"]].mean().T
        .rename(columns={0: "incorrect", 1: "correct"}))""")

md("""## G. Training dataset and trip-grouped folds
For the live demo we build the dataset from a **subset**: 24 training trips with up to 800 points each, plus 3 student-test trips.
The full dataset (1.43 M rows, 80 trips) is built by `scripts/03_build_dataset.py`.""")
code("""def trip_table(tid, part, cap=None):
    T_ = load_inference_inputs(tid, part); G_ = build_graph(T_.track, T_.nodes, T_.arcs)
    xy_ = G_.proj.fwd(T_.track[:, :2]); t_ = T_.track[:, 2]
    la, _, _ = align_trip(G_, xy_, load_reference_route(tid, part))        # labels only
    la = np.where(la >= 0, G_.canon[np.maximum(la, 0)], -1)
    c_, _ = generate_candidates(G_, xy_); f_ = build_features(G_, xy_, t_, c_)
    f_["label_arc"] = la[f_.obs.values]; f_["y"] = (f_.arc.values == f_.label_arc.values).astype(int); f_["trip_id"] = tid
    if cap:
        keep = np.unique(f_.obs)[:: max(1, int(np.ceil(f_.obs.nunique() / cap)))]; f_ = f_[f_.obs.isin(keep)]
    return f_[f_.label_arc >= 0]

t0 = time.time()
rng = np.random.RandomState(42)
train_trips = sorted(rng.choice(list_trips("train"), 24, replace=False))
test_trips = list_trips("student_test")[:3]
tr = pd.concat([trip_table(x, "train", cap=800) for x in train_trips], ignore_index=True)
te = pd.concat([trip_table(x, "student_test") for x in test_trips], ignore_index=True)
print(f"built in {time.time() - t0:.1f} s | train rows {len(tr):,} ({tr.trip_id.nunique()} trips) | test rows {len(te):,} ({te.trip_id.nunique()} trips)")
print(f"positive (correct-candidate) rate: train {tr.y.mean():.1%}, test {te.y.mean():.1%}")""")
code("""from sklearn.model_selection import GroupKFold
folds = list(GroupKFold(n_splits=4).split(tr, tr.y, groups=tr.trip_id))
for k, (a, b) in enumerate(folds):
    assert not set(tr.trip_id.iloc[a]) & set(tr.trip_id.iloc[b])
    print(f"fold {k}: train trips {tr.trip_id.iloc[a].nunique():2d} | validation trips {sorted(tr.trip_id.iloc[b].unique())}")
print("no trip appears in both training and validation of any fold")""")

md("""## H. Model training: five model families (live, subset)
Same model configurations as the full experiment (`src/pathsnap/models.py`). For every model: trip-grouped CV, then fit on all subset trips and evaluate on the student-test subset.
**Top-1** = for each GPS point, is the highest-scoring candidate the labelled arc? (Its denominator includes candidate misses.)""")
code("""from sklearn.metrics import f1_score, log_loss
from pathsnap.models import MODEL_SPECS

def top1(df, p):
    d_ = df[["trip_id", "obs", "arc", "label_arc"]].assign(p=p)
    best = d_.loc[d_.groupby(["trip_id", "obs"]).p.idxmax()]
    n_lab = df.groupby("trip_id").obs.nunique().sum()
    return (best.arc == best.label_arc).sum() / n_lab

specs = dict(MODEL_SPECS)
specs["rf"] = dict(specs["rf"], params=dict(specs["rf"]["params"], n_estimators=60))   # lighter for the live demo
rows = []
for name, sp in specs.items():
    cv = []
    for a, b in folds:
        m = sp["make"](sp["params"]).fit(model_input(tr.iloc[a]), tr.y.iloc[a])
        p = m.predict_proba(model_input(tr.iloc[b]))[:, 1]
        cv.append((f1_score(tr.y.iloc[b], p >= 0.5, average="macro"), top1(tr.iloc[b], p)))
    t0 = time.time(); m = sp["make"](sp["params"]).fit(model_input(tr), tr.y); fit_s = time.time() - t0
    t0 = time.time(); p = m.predict_proba(model_input(te))[:, 1]; inf_s = time.time() - t0
    rows.append(dict(model=name, family=sp["family"], cv_macro_f1=np.mean([c[0] for c in cv]), cv_top1=np.mean([c[1] for c in cv]),
                     test_top1=top1(te, p), test_macro_f1=f1_score(te.y, p >= 0.5, average="macro"),
                     test_log_loss=log_loss(te.y, np.clip(p, 1e-7, 1 - 1e-7)), fit_s=fit_s, infer_s=inf_s))
    print(f"trained {name:7s} in {fit_s:5.1f} s")
    if name == "hgb": hgb = m
demo = pd.DataFrame(rows).set_index("model"); display(demo.round(4))""")
code("""fig, ax = plt.subplots(1, 2, figsize=(13, 4))
demo[["cv_top1", "test_top1"]].plot.bar(ax=ax[0], ylim=(0.6, 1), title="Top-1 accuracy (live subset run)", rot=0)
ax[1].plot(-hgb.train_score_, label="train log loss"); ax[1].plot(-hgb.validation_score_, label="validation log loss")
ax[1].set(title="HistGradientBoosting training curve (boosting iterations)", xlabel="iteration"); ax[1].legend()
plt.tight_layout(); plt.show()""")

md("""## I. Full experiment results (saved outputs)
The live run above uses a subset so it finishes quickly. These are the **full** runs: 80 training trips, 5-fold grouped CV, all 10 student-test trips.
They come from `scripts/04_train_models.py`, `05_tune.py` and `06_final_and_hmm.py`.""")
code("""R = ROOT / "results"
cmp_ = pd.read_csv(R / "models/model_comparison.csv")
display(cmp_[["model", "family", "cv_macro_f1_mean", "cv_top1_mean", "test_top1", "test_cand_macro_f1", "test_log_loss",
              "test_continuity_trip_mean", "fit_s", "infer_ms_per_1k_obs"]].round(4))
print("Bayesian tuning (Optuna TPE) of HistGradientBoosting:")
display(pd.read_csv(R / "tuning/tuned_vs_untuned.csv").drop(columns="params").round(4))
import json; s_ = json.loads((R / "hmm/summary.json").read_text())
print(f"Student-test Top-1: classifier only {s_['obs_weighted_clf_top1']:.4f} -> with HMM/Viterbi {s_['obs_weighted_hmm_top1']:.4f}")""")

md("## J. Final model: end-to-end prediction on one student-test trip (exactly what the API runs)")
code("""from pathsnap.inference import Predictor
pred = Predictor(ROOT / "artifacts")
tid = "00000009"; Tt = load_inference_inputs(tid, "student_test")
o = pred.predict(Tt)
print("timing (s):", {k: round(v, 3) for k, v in o["timing"].items()})
lab_t, _, _ = align_trip(o["G"], o["xy"], load_reference_route(tid, "student_test"))   # evaluation only, after prediction
lab_t = np.where(lab_t >= 0, o["G"].canon[np.maximum(lab_t, 0)], -1); al_ = lab_t >= 0
print(f"Top-1 classifier only: {(o['clf_arc'] == lab_t)[al_].mean():.4f} | with HMM: {(o['hmm_arc'] == lab_t)[al_].mean():.4f}")
display(pd.DataFrame({"obs": np.arange(len(lab_t)), "classifier_arc": o["clf_arc"], "hmm_arc": o["hmm_arc"],
                      "label_arc": lab_t, "status": o["status"]}).iloc[100:110])""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).with_name("PathSnap_walkthrough.ipynb")
nbf.write(nb, out)
print("wrote", out)
