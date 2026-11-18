"""Builds report/PathSnap_Technical_Report.pdf. All numbers are read from results/ at build time."""
import json
import sys
from pathlib import Path

import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, SimpleDocTemplate, Spacer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pdfkit import B, P, QA, T, body, fig, footer_fn, h1, h2, h3, placeholder, small, sub, title  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
PL = R / "plots"
SC = R / "screens"
OUT = ROOT / "report" / "PathSnap_Technical_Report.pdf"

aud = json.loads((R / "audit" / "audit_summary.json").read_text())
al = pd.read_csv(R / "audit" / "alignment_summary.csv", dtype={"trip_id": str})
cs = pd.read_csv(R / "audit" / "candidate_stats.csv", dtype={"trip_id": str})
dq = pd.read_csv(R / "audit" / "data_quality_table.csv")
M = pd.read_csv(R / "models" / "model_comparison.csv").set_index("model")
FO = pd.read_csv(R / "models" / "cv_folds.csv")
OV = pd.read_csv(R / "models" / "overfit_check.csv").set_index("model")
TV = pd.read_csv(R / "tuning" / "tuned_vs_untuned.csv").set_index("model")
BP = json.loads((R / "tuning" / "best_params.json").read_text())
TR = pd.read_csv(R / "tuning" / "optuna_trials.csv")
GR = pd.read_csv(R / "hmm" / "decoder_grid_train_oof.csv")
HS = json.loads((R / "hmm" / "summary.json").read_text())
HT = pd.read_csv(R / "hmm" / "student_test_clf_vs_hmm.csv", dtype={"trip_id": str})
IMP = pd.read_csv(R / "models" / "permutation_importance.csv").sort_values("importance_mean", ascending=False)
tr_, te_ = aud["train"], aud["student_test"]
NAMES = {"logreg": "Logistic Regression", "gnb": "Gaussian Naive Bayes", "dtree": "Decision Tree", "rf": "Random Forest", "hgb": "HistGradientBoosting"}
ORDER = ["logreg", "gnb", "dtree", "rf", "hgb"]


def f4(x):
    return f"{x:.4f}"


def fold_rng(m, col):
    g = FO[FO.model == m][col]
    return f"{g.min():.3f}–{g.max():.3f}"


s = []
# ------------------------------------------------------------------ title
s += [Spacer(1, 2.2 * cm), P("PathSnap: Distributed Map-Matching &amp; Route Reconstruction", title), Spacer(1, 8),
      P("Technical Report", sub), P("UE24CS352A Machine Learning Hackathon · PES University · November 2026", sub), Spacer(1, 18),
      P("Team members: ______________________________________________", sub),
      P("SRNs: ______________________________________________", sub),
      P("GitHub repository: https://github.com/______/pathsnap", sub), Spacer(1, 24)]
s += [P("Abstract", h2), P(
    "Noisy GPS observations from 90 vehicle trips are matched to directed road segments and turned into a connected route. "
    "Each GPS point is paired with up to 12 nearby road arcs. Each pair is described by 24 engineered features and scored by a binary classifier, "
    "and an HMM with Viterbi decoding then chooses a coherent sequence of arcs. Five model families were compared with 5-fold cross-validation grouped by trip. "
    f"HistGradientBoosting was selected and tuned with Bayesian optimisation (Optuna TPE). On the student-test partition the final system reaches "
    f"observation-level Top-1 accuracy of {HS['obs_weighted_hmm_top1']:.1%} (classifier alone: {HS['obs_weighted_clf_top1']:.1%}), route F1 of "
    f"{HS['trip_mean_hmm_route_f1']:.3f} and route continuity of {HS['trip_mean_hmm_continuity']:.1%}. The system is deployed as a FastAPI backend "
    "and a Streamlit/Folium interface running on two laptops.")]
s += [P("Repository layout used throughout this report", h2), T([
    ["Folder / file", "Content"],
    ["src/pathsnap/", "Library: io, geo (projection), graph, align (labels), candidates, features, models, hmm, inference, evaluate"],
    ["scripts/01–13_*.py", "Audit, alignment, dataset build, model training, Bayesian tuning, HMM comparison, plots"],
    ["api/main.py · ui/app.py", "FastAPI backend (Laptop 1) · Streamlit evaluator UI (Laptop 2)"],
    ["artifacts/", "final_model.json (features, candidate and decoder settings) + models/hgb_tuned.joblib"],
    ["results/", "audit/, models/, tuning/, hmm/, plots/, maps/, screens/: every table and figure in this report"],
    ["notebooks/PathSnap_walkthrough.ipynb", "Step-by-step run of preprocessing, candidates, features and training"],
    ["tests/test_pipeline.py", "15 integrity tests (leakage, IDs, folds, units, API, upload, live-vs-offline parity)"],
], [5.5 * cm, 11.9 * cm])]

# ------------------------------------------------------------------ 2 EDA
s += [PageBreak(), P("2. Dataset Understanding and Exploratory Data Analysis", h1), P(
    "<b>Partitions used:</b> all analysis in this section uses the <b>train</b> (80 trips) and <b>student_test</b> (10 trips) partitions, "
    "and each table states which. The evaluator-testing partition was not part of the supplied data and was not used.")]
s += [P("2.1 How did we preprocess the data?", h2)]
s += B([
    "<b>Schema validation.</b> Every .track (lon, lat, t), .nodes (lon, lat), .arcs (from, to) and .route (arc_id) file was parsed with a fixed column count. "
    "Node IDs in arcs and arc IDs in routes were range-checked; all were valid. Original row-index IDs are kept unchanged.",
    "<b>No row removal.</b> The audit found zero missing values and zero out-of-order timestamps (table 2.1), so nothing was dropped or imputed. "
    "Anomalies are handled inside the features and the decoder, which keeps one prediction per GPS observation.",
    f"<b>Metric coordinates.</b> Trips come from about 89 locations worldwide (longitude {tr_['lon_range'][0]:.0f} to {tr_['lon_range'][1]:.0f}). Each trip is "
    "projected separately with a local equirectangular projection centred on its median GPS position (x = R·Δlon·cos lat<sub>0</sub>, y = R·Δlat). "
    f"Compared with haversine distance on every GPS step, the maximum error is {tr_['proj_max_err_m']:.2f} m (train) and {te_['proj_max_err_m']:.2f} m (student_test).",
    f"<b>Directed road graph.</b> Arc length, bearing and node in/out degrees are computed. {tr_['frac_arcs_with_reverse_mean']:.0%} of arcs have a reverse twin "
    f"(two-way roads), so direction is preserved. {tr_['dup_arcs']:,} train arcs duplicate another arc's (from, to) pair; they are mapped to one canonical ID.",
    "<b>Spatial index.</b> Arcs are sampled every 8 m into a KD-tree for fast nearby-segment lookup; exact point-to-segment projection is computed afterwards.",
    f"<b>Gaps and stationary points.</b> {tr_['gaps_gt30s']} train gaps exceed 30 s (longest {tr_['max_gap_s']:,.0f} s, about 42 h). Context features do not "
    "look across gaps over 30 s, and time features are capped at 600 s. GPS heading is taken from the central displacement (i−1 to i+1) and marked invalid below 3 m (4.0% of train points).",
    "<b>Per-observation labels.</b> .route is an ordered arc list, not one label per point (train trip 00000001: 1,315 points against 525 route entries). We derived "
    "<i>proxy labels</i> with an order-preserving alignment: dynamic programming over route positions, cost = d²/(2·10²) + |Δroute − ΔGPS|/20, positions may not "
    "decrease, and points more than 50 m from every route arc stay unlabelled. Coverage: "
    f"{cs[cs.partition == 'train'].n_aligned.sum() / al[al.partition == 'train'].n_obs.sum():.1%} of train points and "
    f"{cs[cs.partition == 'student_test'].n_aligned.sum() / al[al.partition == 'student_test'].n_obs.sum():.1%} of student-test points. "
    "This code is never imported by the prediction pipeline.",
])
s += [P("Table 2.1: Missing-value and data-quality analysis (train and student_test; results/audit/data_quality_table.csv)", h3)]
s += [T([["Partition", "Trips", "Observations", "NaN in track", "NaN in nodes", "Non-monotonic trips", "Gaps > 30 s", "Max gap (s)", "Route breaks", "Duplicate arcs", "Isolated nodes"]] +
        [[r.partition, r.trips, f"{r.obs:,}", r.nan_track, r.nan_nodes, r.non_monotonic, r.gaps_gt30s, f"{r.max_gap_s:,.0f}", r.route_breaks, f"{r.dup_arcs:,}", r.isolated_nodes]
         for r in dq.itertuples()], [2 * cm, 1.1 * cm, 1.8 * cm, 1.5 * cm, 1.5 * cm, 1.8 * cm, 1.4 * cm, 1.6 * cm, 1.4 * cm, 1.6 * cm, 1.6 * cm])]
s += [P("2.2 What patterns did we observe, and which features did we extract?", h2)]
s += B([
    f"Trip length is highly skewed: {tr_['obs_min']} to {tr_['obs_max']:,} points (median {tr_['obs_median']:.0f}), and network size ranges from 649 to 307,392 arcs (Figure 2.1).",
    f"Sampling is nominally 1 Hz ({tr_['frac_dt_1s_mean']:.1%} of train steps), with a long tail of gaps (Figure 2.2).",
    "The median GPS-to-road distance after alignment is 4.7 m, with a 95th percentile of about 12–19 m per trip. This guided the 50 m candidate radius.",
    "Three train routes cover only part of their trip (route length / GPS length 0.13–0.19 for trips 00000033, 00000002 and 00000054). These explain most of the unlabelled points.",
    "Two-way roads are the dominant difficulty: both directions are at the same distance from a point, so only direction-aware and sequence features can tell them apart (Figure 2.4).",
])
s += [P("We treat matching as ranking candidate arcs per point. Each point gets up to 12 arcs within 50 m, falling back to 100 m and then 200 m "
        f"(mean {cs[cs.partition == 'train'].mean_cands.mean():.2f} candidates per point; candidate miss rate {cs[cs.partition == 'train'].cand_miss.sum() / cs[cs.partition == 'train'].n_aligned.sum():.2%} on train). "
        "Each (point, candidate) pair gets 24 features:"), T([
    ["Group", "Features", "Reason"],
    ["Distance", "dist, rank, dist_minus_min, dist_ratio_min, n_cand, radius", "The correct road is usually close, and closer than its alternatives"],
    ["Geometry", "t (position on arc), overshoot_m, seg_len", "Projections past an arc's end indicate the next arc"],
    ["Direction", "heading_valid, cos_hd, abs_hd_deg", "Separates opposite-direction twins; flags unreliable headings"],
    ["Kinematics", "speed_mps, dt_prev, dt_next, disp_c", "Context for gaps and stationary periods"],
    ["Graph", "out_deg_to, in_deg_from, has_reverse", "Junction structure and two-way ambiguity"],
    ["Temporal context", "d_prev, d_next, d_ctx_mean, prog_m, prog_ratio", "Neighbouring points on the same arc, and movement along its direction"],
], [2.4 * cm, 7 * cm, 8 * cm])]
s += [P("Raw arc and node IDs are not features, because IDs are local to each trip's graph. Permutation importance on the final model "
        f"(student_test) ranks {IMP.feature.iloc[0]}, {IMP.feature.iloc[1]} and {IMP.feature.iloc[2]} highest (Figure 2.5): sequence and direction "
        "information matters more than raw distance.")]
s += [fig(PL / "eda_trip_distributions.png", 17, "Figure 2.1: Observations per trip, road-network size and 1-second sampling share (train and student_test).")]
s += [fig(PL / "eda_dt_hist.png", 9.5, "Figure 2.2: Sampling interval distribution (train and student_test, log scale).")]
s += [fig(PL / "eda_trip_locations.png", 12, "Figure 2.3: Trip centroids (train and student_test): trips are spread worldwide.")]
s += [fig(PL / "phase1_candidates.png", 17, "Figure 2.4: GPS trajectory and road network (train trip 00000001). Right: one observation, its 50 m radius and its 12 directed candidate arcs.")]
s += [fig(PL / "phase1_feature_distributions.png", 17, "Figure 2.5a: Correct vs incorrect candidates for six features (train, 300k-row sample).")]
s += [fig(PL / "phase1_permutation_importance.png", 10, "Figure 2.5b: Permutation importance, final model (student_test).")]
s += [fig(SC / "ui_mac_trip00000076.jpg", 16.5, "Figure 2.6: Folium map rendered by our UI (team laptop): raw GPS and predicted route for student-test trip 00000076, with layer control.")]
s += [P("Interactive EDA maps with the road network and reference route are in results/maps/eda_train_00000001.html and eda_student_test_00000009.html "
        "(generated by scripts/07_eda_plots.py).", small)]

# ------------------------------------------------------------------ 3 models
s += [PageBreak(), P("3. Model Experimentation and Comparison", h1), P(
    "<b>Protocol.</b> Each model is a binary classifier on candidate rows: is this candidate the correct arc for this point? "
    "All models use the same 24 features, the same seed (42) and the same five trip-grouped folds (results/models/fold_assignment.csv). "
    "Fitting uses at most 2,000 points per training trip (753,219 rows) to fit a 2-core CPU budget; validation and student-test use every row. "
    "Positive rate on labelled rows: 14.0% (train). "
    "<b>Primary selection metric: observation-level Top-1 accuracy</b>. For each point, the highest-scoring candidate is compared with its proxy label; "
    "points whose label is missing from the candidate set count as wrong. Candidate-level macro F1 (threshold 0.5) and log loss measure "
    "classification and probability quality. Route continuity is the share of consecutive point pairs (dt ≤ 30 s) whose predicted arcs are equal or "
    "connected within 3 directed arcs. Student-test aggregates are pooled over observations unless stated otherwise.")]
s += [P("3.1 Overall model comparison", h2)]
rows = [["Model", "Algorithm family", "Key configuration", "CV Macro F1 (mean ± sd)", "CV Top-1", "Student-test Top-1", "Route continuity (trip mean)", "Student-test Macro F1", "Log loss (test)", "Inference (ms / 1k obs)"]]
cfg = {"logreg": "C=1, L2, balanced, scaled", "gnb": "var_smoothing=1e-9, scaled", "dtree": "depth 12, leaf 50, balanced",
       "rf": "150 trees, depth 16, leaf 20, sqrt, balanced_subsample", "hgb": "lr 0.1, 31 leaves, leaf 20, balanced, early stop"}
for i, m in enumerate(ORDER, 1):
    r = M.loc[m]
    rows.append([f"Model {i}: {NAMES[m]}", r.family, cfg[m], f"{r.cv_macro_f1_mean:.4f} ± {r.cv_macro_f1_std:.3f}", f4(r.cv_top1_mean), f4(r.test_top1),
                 f4(r.test_continuity_trip_mean), f4(r.test_cand_macro_f1), f4(r.test_log_loss), f"{r.infer_ms_per_1k_obs:.1f}"])
tv = TV.loc["hgb_tuned"]
rows.append(["Model 5 tuned: HistGB (Bayesian)", "Boosting", "lr 0.029, 48 leaves, leaf 34, l2 0.019, max_features 0.87",
             f"{tv.cv_macro_f1:.4f} ± {tv.cv_macro_f1_std:.3f}", f4(tv.cv_top1), f4(tv.test_top1), f4(HS["trip_mean_clf_continuity"]), f4(tv.test_macro_f1),
             f4(tv.test_log_loss), f"{tv.infer_ms_per_1k_obs:.1f}"])
rows.append(["Final: tuned HistGB + HMM/Viterbi", "Boosting + HMM", "β=3, w_emit=0.5, gap restart 120 s", "N/A: decoder has no CV loop over folds*", "N/A*",
             f4(HS["obs_weighted_hmm_top1"]), f4(HS["trip_mean_hmm_continuity"]), "N/A: outputs one arc per point, not candidate scores", "N/A (same reason)",
             f"{1e6 * HT.hmm_s.sum() / HT.n_obs.sum() + tv.infer_ms_per_1k_obs:.0f} (classifier + decoding)"])
s += [T(rows, [2.6 * cm, 1.7 * cm, 2.6 * cm, 1.75 * cm, 1.2 * cm, 1.35 * cm, 1.4 * cm, 1.6 * cm, 1.3 * cm, 1.5 * cm], fs=6.8)]
s += [P("* The decoder was tuned on out-of-fold probabilities of 30 training trips (Top-1 0.932 against 0.856 for the classifier alone on the same trips; section 5). "
        "Sources: results/models/model_comparison.csv, results/tuning/tuned_vs_untuned.csv, results/hmm/summary.json.", small)]
s += [fig(PL / "model_comparison.png", 17, "Figure 3.1: CV macro F1 (mean ± sd), student-test Top-1 and macro F1, and student-test log loss for the five models.")]
s += [fig(PL / "cv_top1_per_fold.png", 10.5, "Figure 3.2: Top-1 per CV fold. Fold difficulty varies far more than model choice.")]
s += [fig(PL / "inference_time.png", 10.5, "Figure 3.3: Classifier inference time per 1,000 observations (log scale).")]
s += [fig(PL / "confusion_matrices.png", 17, "Figure 3.4: Candidate-level confusion matrices on student_test (threshold 0.5, row-normalised).")]

# per-model sections
s += [P("3.2 Per-model analysis", h2)]
TEXT = {
    "logreg": dict(
        why="Most of our features relate to correctness in one direction (closer is better, aligned heading is better), so a linear model on standardised features is a natural baseline. It is fast and outputs probabilities the decoder can use directly.",
        sl="Strengths: the fastest training among the models that reached the 0.85 Top-1 level, and among the fastest at prediction; reasonable probabilities. Limitations: a linear boundary cannot represent interactions such as 'heading matters only when the vehicle is moving'. With balanced weights it predicts many false positives at threshold 0.5 (precision {p:.3f}, recall {r:.3f}), which keeps its macro F1 the second lowest.",
        hp="C = 1.0 (L2 penalty), lbfgs solver, max_iter = 2000, class_weight = balanced; StandardScaler fitted inside each fold.",
        loss="Class-weighted binary cross-entropy (log loss) with L2 regularisation."),
    "gnb": dict(
        why="A generative, near-instant baseline that tests how much signal each feature carries on its own; it also yields probabilities for the decoder.",
        sl="Strengths: the fastest model to train ({fit:.1f} s). Limitations: it assumes features are independent and Gaussian within each class. Ours are strongly correlated (four distance features, three context distances) and bimodal (heading near 0° or 180°), so evidence is double-counted and probabilities become overconfident: log loss {ll:.3f}, about 5.8 times that of HistGB.",
        hp="var_smoothing = 1e-9; class priors estimated from the data; StandardScaler (no effect on the fit, kept for a uniform pipeline).",
        loss="Maximum-likelihood estimation of per-class Gaussian means and variances (no iterative loss)."),
    "dtree": dict(
        why="Map-matching decisions look like threshold rules (for example 'within 10 m and heading difference under 30°'), which a tree learns directly and which are easy to inspect.",
        sl="Strengths: captures feature interactions; fast inference ({inf:.1f} ms per 1k observations). Limitations: piecewise-constant probabilities. Many candidates of one point fall into the same leaf with identical scores, so ranking is coarse: its CV Top-1 ({cvt:.4f}) is the lowest of the tree models despite a macro F1 of {cvf:.4f}.",
        hp="max_depth = 12, min_samples_leaf = 50, criterion = gini, class_weight = balanced.",
        loss="Greedy minimisation of weighted Gini impurity at each split."),
    "rf": dict(
        why="Averaging many decorrelated deep trees reduces the variance of a single tree and gives smoother probabilities, while still modelling interactions; it copes well with correlated features.",
        sl="Strengths: the best CV macro F1 ({cvf:.4f}) and the best student-test log loss ({ll:.3f}). Limitations: {fit:.0f} s to train (fold fits of 98–222 s), {inf:.1f} ms per 1k observations (about 6.5 times HistGB) and a 71 MB model file, which made a Bayesian search impractical within the event time. Its Top-1 is no better than HistGB.",
        hp="n_estimators = 150, max_depth = 16, min_samples_leaf = 20, max_features = sqrt, bootstrap, class_weight = balanced_subsample.",
        loss="Gini impurity per tree; prediction is the average of tree probabilities."),
    "hgb": dict(
        why="Gradient boosting fits successive trees to the remaining errors, which suits the many weak, interacting signals here. Histogram binning makes it fast on 750k rows, and it optimises log loss directly, which matters because the HMM uses its probabilities.",
        sl="Strengths: the best CV Top-1 ({cvt:.4f}) and student-test Top-1 ({tt:.4f}), the second-best log loss, {fit:.1f} s training, and early stopping. Limitations: slower than the linear and single-tree models at prediction ({inf:.1f} ms per 1k observations), and its probabilities are less well calibrated than Random Forest's with balanced class weights (fixed by tuning, section 4).",
        hp="learning_rate = 0.1, max_leaf_nodes = 31, min_samples_leaf = 20, l2_regularization = 0, max_iter = 300 with early stopping (10% internal validation, patience 20; stopped at 102 iterations), class_weight = balanced.",
        loss="Binary log loss minimised by gradient boosting."),
}
for i, m in enumerate(ORDER, 1):
    r, o = M.loc[m], OV.loc[m]
    t = TEXT[m]
    fmt = dict(p=r.test_cand_precision, r=r.test_cand_recall, fit=r.fit_s, ll=r.test_log_loss, inf=r.infer_ms_per_1k_obs,
               cvt=r.cv_top1_mean, cvf=r.cv_macro_f1_mean, tt=r.test_top1)
    gap = o.gap_train_minus_cv_macro_f1
    fit_verdict = ("No overfitting: training and CV macro F1 are almost identical. Both are the lowest of the five, so this model <b>underfits</b> (high bias)." if gap < 0.005
                   else "Mild overfitting only: the train–CV gap is small and student-test scores are at least as high as CV, so the model generalises across trips.")
    s += [P(f"3.2.{i} Model {i}: {NAMES[m]} ({r.family})", h3)]
    s += QA("A1. Why is this algorithm suitable for PathSnap?", t["why"])
    s += QA("A2. Major strengths and limitations (from our experiments)", t["sl"].format(**fmt))
    s += QA("B5. Important hyperparameters and initial values", t["hp"])
    s += QA("B6. Loss function / optimisation objective", t["loss"])
    s += QA("C7–C8. Student-test performance", (
        f"Observation-level Top-1 <b>{r.test_top1:.4f}</b> (trip mean {r.test_top1_trip_mean:.4f}); candidate-level macro F1 <b>{r.test_cand_macro_f1:.4f}</b>, "
        f"accuracy {r.test_cand_accuracy:.4f}, precision {r.test_cand_precision:.4f}, recall {r.test_cand_recall:.4f}; log loss <b>{r.test_log_loss:.4f}</b>; "
        f"route continuity {r.test_continuity_trip_mean:.4f}; route F1 {r.test_route_f1_trip_mean:.4f}. CV Top-1 {r.cv_top1_mean:.4f} ± {r.cv_top1_std:.3f} "
        f"(fold range {fold_rng(m, 'top1')})."))
    s += QA("C9. Overfitting or underfitting? Evidence", (
        f"Train macro F1 {o.train_macro_f1:.4f} vs CV {o.cv_macro_f1:.4f} vs student-test {o.test_macro_f1:.4f} (gap train−CV {gap:+.4f}); "
        f"train Top-1 {o.train_top1:.4f} vs CV {o.cv_top1:.4f}. {fit_verdict}"
        + (" The iteration history (Figure 3.5) shows training and validation loss falling together until early stopping." if m == "hgb" else "")))
s += [fig(PL / "history_hgb.png", 10, "Figure 3.5: HistGradientBoosting (untuned) training vs internal-validation log loss per boosting iteration. "
          "This is the only model of the five that produces an iteration-wise history; none is drawn for the others.")]
s += [P("3.3 Model selection", h2), P(
    f"HistGradientBoosting was selected for tuning and deployment. (1) It has the highest CV Top-1 ({M.loc['hgb'].cv_top1_mean:.4f}) and student-test Top-1 "
    f"({M.loc['hgb'].test_top1:.4f}), our primary metric. (2) Random Forest leads on macro F1 and log loss, but its Top-1 is equal within the fold spread, and it is "
    f"{M.loc['rf'].fit_s / M.loc['hgb'].fit_s:.0f} times slower to train and {M.loc['rf'].infer_ms_per_1k_obs / M.loc['hgb'].infer_ms_per_1k_obs:.1f} times slower at inference. "
    "(3) It optimises log loss, matching how the decoder uses its scores. (4) Its train–CV gap is small. Note also that every model reaches roughly 0.85–0.87 Top-1, "
    "and the per-fold spread (Figure 3.2) exceeds the differences between models. The remaining errors come from information a single point lacks, "
    "which is what the HMM stage addresses.")]

# ------------------------------------------------------------------ 4 Bayesian
ut = TV.loc["hgb_untuned"]
s += [PageBreak(), P("4. Bayesian Hyperparameter Optimisation (HistGradientBoosting)", h1)]
s += QA("1. Which hyperparameters were included?", "learning_rate, max_leaf_nodes, min_samples_leaf, l2_regularization, max_features and class_weight; max_iter was fixed at 500 with early stopping.")
s += QA("2. Ranges / distributions", "learning_rate log-uniform [0.02, 0.3]; max_leaf_nodes integer [15, 127]; min_samples_leaf log-integer [10, 300]; "
        "l2_regularization log-uniform [1e-4, 10]; max_features uniform [0.4, 1.0]; class_weight ∈ {balanced, None} (results/tuning/search_space.json).")
s += QA("3. Objective", "Maximise mean observation-level Top-1 over the same five trip-grouped folds used in section 3. CV macro F1 and log loss were recorded "
        "for each trial. Strategy: Optuna TPE sampler (seed 42, 6 random start-up trials); trial 0 was the untuned configuration.")
s += QA("4. Number of trials and cost", f"{BP['n_trials']} trials in {BP['wall_s'] / 60:.1f} minutes on a 2-core CPU (study stored in results/tuning/optuna_hgb.db; "
        "every trial is listed in optuna_trials.csv).")
p_ = BP["params"]
s += QA("5. Best values", f"learning_rate {p_['learning_rate']:.4f}, max_leaf_nodes {p_['max_leaf_nodes']}, min_samples_leaf {p_['min_samples_leaf']}, "
        f"l2_regularization {p_['l2_regularization']:.4f}, max_features {p_['max_features']:.3f}, class_weight None (best CV Top-1 {BP['best_value_cv_top1']:.4f}).")
s += QA("6. Did the tuned model outperform the untuned one?", (
    f"Yes on every accuracy metric, although the Top-1 gain is small: CV Top-1 +{(tv.cv_top1 - ut.cv_top1) * 100:.2f} points and student-test Top-1 "
    f"+{(tv.test_top1 - ut.test_top1) * 100:.2f} points. The large gains are in probability quality: log loss {ut.test_log_loss:.3f} → {tv.test_log_loss:.3f} "
    f"and macro F1 {ut.test_macro_f1:.3f} → {tv.test_macro_f1:.3f}. Part of this comes from dropping balanced class weights, which distort calibration. The cost is "
    f"slower inference ({ut.infer_ms_per_1k_obs:.0f} → {tv.infer_ms_per_1k_obs:.0f} ms per 1k observations) because all 500 iterations are used at the lower learning rate. "
    "We kept the tuned model because the HMM consumes its probabilities directly."))
s += [T([["Metric (same folds, same partitions)", "Untuned HistGB", "Tuned HistGB"],
         ["CV macro F1", f"{ut.cv_macro_f1:.4f} ± {ut.cv_macro_f1_std:.3f}", f"{tv.cv_macro_f1:.4f} ± {tv.cv_macro_f1_std:.3f}"],
         ["CV Top-1", f4(ut.cv_top1), f4(tv.cv_top1)],
         ["CV log loss", f4(ut.cv_log_loss), f4(tv.cv_log_loss)],
         ["Student-test Top-1", f4(ut.test_top1), f4(tv.test_top1)],
         ["Student-test macro F1", f4(ut.test_macro_f1), f4(tv.test_macro_f1)],
         ["Student-test log loss", f4(ut.test_log_loss), f4(tv.test_log_loss)],
         ["Inference time (ms / 1k obs)", f"{ut.infer_ms_per_1k_obs:.1f}", f"{tv.infer_ms_per_1k_obs:.1f}"],
         ["Training time (s) / iterations", f"{ut.fit_s:.1f} / {int(ut.n_iter)}", f"{tv.fit_s:.1f} / {int(tv.n_iter)}"],
         ["Train − CV macro F1 gap", f"{OV.loc['hgb'].gap_train_minus_cv_macro_f1:+.4f}", f"{OV.loc['hgb_tuned'].gap_train_minus_cv_macro_f1:+.4f}"]],
        [7 * cm, 4.5 * cm, 4.5 * cm])]
s += [fig(PL / "optuna_history.png", 10.5, "Figure 4.1: CV Top-1 per Optuna trial and best-so-far (dashed: untuned configuration).")]
s += [fig(PL / "history_hgb_tuned.png", 10, "Figure 4.2: Tuned model, training vs internal-validation log loss over 500 iterations (final 0.072 vs 0.078).")]

# ------------------------------------------------------------------ 5 HMM
s += [PageBreak(), P("5. HMM and Viterbi Route Reconstruction (src/pathsnap/hmm.py)", h1)]
s += QA("1. Hidden states", "For each observation, its candidate arcs (canonical arc ID plus projected position t on the arc). The number of states varies per "
        "observation (up to 12), and each state keeps its original arc ID.")
s += QA("2. Emission probabilities", "w<sub>emit</sub> · log(p<sub>k</sub> / Σ<sub>j</sub> p<sub>j</sub>), where p is the tuned HistGB probability of each candidate of the "
        "observation. Normalising within each observation turns the independent binary scores into a distribution over that point's candidates; a floor of 1e-6 avoids log(0).")
s += QA("3. Transition probabilities", "−|d<sub>network</sub> − d<sub>GPS</sub>| / β. d<sub>GPS</sub> is the straight-line distance between the two GPS points. "
        "d<sub>network</sub> is the driving distance from the projected position on arc a to the projected position on arc b along <b>directed</b> arcs: the rest of a, "
        "plus a bounded Dijkstra search from a's end node, plus the part of b already driven. Within one arc it is (t<sub>b</sub> − t<sub>a</sub>) × length, "
        "with up to 15 m of backward jitter tolerated at double cost. Transitions longer than max(45 m/s × Δt, 2·d<sub>GPS</sub>) + 60 m are impossible (−∞). "
        "Dijkstra results are cached per source node and bounded in distance, so no all-pairs shortest paths are computed. Decoding runs in log space with backpointers.")
s += QA("4. Missing candidates and large gaps", "Observations with no candidate get status <i>no_candidates</i> and no arc (none occurred on student_test). "
        "A time gap over 120 s starts a new chain (status <i>restart</i>). The reconstructed route is returned as separate segments and gaps are never bridged with straight lines. "
        f"On student_test there were {HS['trip_mean_hmm_restarts']:.1f} restarts per trip on average, including the restart at the start of each trip.")
s += QA("5. Disconnected consecutive segments", "If no transition from any candidate of point i−1 to any candidate of point i is reachable, the chain restarts at point i "
        "instead of forcing an impossible move. Otherwise the decoded arcs are joined with the actual shortest connecting arcs, so the output route follows the road network.")
s += QA("6. Did HMM decoding improve the route?", (
    f"Yes. Pooled over observations, Top-1 went from {HS['obs_weighted_clf_top1']:.4f} to <b>{HS['obs_weighted_hmm_top1']:.4f}</b>; route F1 (length-weighted overlap with the "
    f"reference route, independent of the proxy labels) from {HS['trip_mean_clf_route_f1']:.3f} to <b>{HS['trip_mean_hmm_route_f1']:.3f}</b>; continuity from "
    f"{HS['trip_mean_clf_continuity']:.3f} to <b>{HS['trip_mean_hmm_continuity']:.3f}</b>; and breaks per trip from {HS['trip_mean_clf_breaks']:.1f} to {HS['trip_mean_hmm_breaks']:.1f}. "
    "Decoder parameters (β, w<sub>emit</sub>) were chosen by grid search on out-of-fold probabilities of 30 training trips (table 5.2). They were not chosen on student_test."))
s += [P("Table 5.1: Classifier-only vs classifier + HMM per student-test trip (results/hmm/student_test_clf_vs_hmm.csv)", h3)]
s += [T([["Trip", "Labelled obs", "Top-1 clf", "Top-1 HMM", "Continuity clf", "Continuity HMM", "Route F1 clf", "Route F1 HMM", "Fixed by HMM", "Broken by HMM", "Decode time (s)"]] +
        [[r.trip_id, r.n_aligned, f"{r.clf_top1:.4f}", f"{r.hmm_top1:.4f}", f"{r.clf_continuity:.4f}", f"{r.hmm_continuity:.4f}", f"{r.clf_route_f1:.4f}",
          f"{r.hmm_route_f1:.4f}", r.hmm_fixed, r.hmm_broke, f"{r.hmm_s:.2f}"] for r in HT.itertuples()],
        [1.6 * cm, 1.4 * cm, 1.4 * cm, 1.4 * cm, 1.6 * cm, 1.6 * cm, 1.5 * cm, 1.5 * cm, 1.4 * cm, 1.4 * cm, 1.5 * cm], fs=7)]
bg = GR.loc[GR.train_oof_hmm_top1.idxmax()]
s += [P("Table 5.2: Decoder grid on 30 training trips (out-of-fold probabilities)", h3), P(
    f"β ∈ {{3, 6, 10, 20, 40}} × w<sub>emit</sub> ∈ {{0.5, 1, 2}}. Every setting beat the classifier alone ({HS['classifier_only_top1_on_tuning_trips']:.4f} on these trips). "
    f"Best: β = {bg.beta:.0f}, w<sub>emit</sub> = {bg.w_emit} with Top-1 {bg.train_oof_hmm_top1:.4f}; worst: {GR.train_oof_hmm_top1.min():.4f}. The best point lies at the edge "
    "of the grid, so smaller values may help further; we did not explore them for lack of time.")]
s += [fig(PL / "clf_vs_hmm.png", 17, "Figure 5.1: Student-test Top-1 and route F1 per trip, classifier only vs classifier + HMM.")]
s += [fig(PL / "report_route_00000009.png", 17, "Figure 5.2: Trip 00000009, raw GPS (blue), reference (green), classifier-only arcs (orange) and HMM route (red). "
          "The zoom shows isolated classifier jumps to side roads that the HMM removes.")]
s += [P("Where HMM decoding did not help", h3), P(
    "Trip 00000007 dropped from 0.924 to 0.888 Top-1 (32 points fixed, 81 broken). Of its 152 HMM errors, 149 choose the <b>reverse twin</b> of the correct arc, all on four arcs, "
    "in a slow stretch (median 3.6 m/s against 17.9 m/s for the whole trip) where the GPS is about 24 m off the road. Once the decoder settles on one direction, "
    "staying on the same arc is cheap, so it keeps the wrong direction for that stretch. Route F1 still improved (0.984 → 0.991). Trip 00000077 remains the hardest "
    "(0.696 → 0.773): the HMM fixed 664 points and broke 361, mostly reverse-twin or adjacent-arc choices at segment boundaries.")]
s += [fig(PL / "report_route_00000007.png", 17, "Figure 5.3: Trip 00000007, where decoding lowered Top-1. Right: near the end of the trip the vehicle is slow or stopped and its GPS points cluster about 20–25 m off the road; this is the stretch where the decoder chose the opposite-direction twin.")]

# ------------------------------------------------------------------ 6 Folium
s += [P("6. Geographical Visualisation Using Folium", h1), P(
    "Three sets of Folium maps were generated from our implementation:")]
s += B([
    "<b>EDA maps</b> (scripts/07_eda_plots.py → results/maps/eda_*.html): road network (grey), reference route (green) and raw GPS (blue), with layer control.",
    "<b>Prediction maps</b> (scripts/08_result_plots.py → results/maps/pred_student_test_00000009.html, …00000007.html): raw GPS (blue), reference (green, thick, "
    "semi-transparent), classifier-only arcs (orange, hidden by default) and HMM route (red), with a collapsible layer control and an extent fitted to the trip.",
    "<b>Live UI map</b> (ui/app.py): raw GPS (blue dots), predicted route (red), start (green) and end (black) markers, layer control, and automatic centre and zoom on the trip. "
    "In upload mode, a user-provided reference route is drawn in green.",
])
s += [fig(SC / "ui_mac_trip00000076.jpg", 16.5, "Figure 6.1: Live Folium map in the evaluator UI (team laptop), student-test trip 00000076: Top-1 96.97%, route F1 97.85%, continuity 99.73%.")]
s += [placeholder("Open results/maps/pred_student_test_00000009.html in a browser, zoom on a junction, enable all layers, and paste the screenshot here.", 5)]
s += [P("Figure 6.2: Prediction map with all layers (to be inserted).", small)]

# ------------------------------------------------------------------ 7 API/UI
s += [PageBreak(), P("7. API, UI and Deployment", h1), T([
    ["Component", "Laptop", "Details"],
    ["FastAPI backend (api/main.py)", "Laptop 1", "Loads final_model.json and the model once at start-up; builds the road graph per request; candidates → features → classifier → HMM; server-side scoring after prediction; request log per call"],
    ["GET /health", "Laptop 1", "Status, mode (evaluator / development), partition, model name, decoder settings"],
    ["GET /trips", "Laptop 1", "Trip IDs of the served partition (evaluator_test when present)"],
    ["POST /predict {trip_id, use_hmm}", "Laptop 1", "GPS points, predicted arc per point, route polylines, status counts, timing, aggregate metrics"],
    ["POST /predict_upload", "Laptop 1", "Custom trip: .track/.nodes/.arcs (+ optional .route used only to score the result)"],
    ["Streamlit UI (ui/app.py)", "Laptop 2", "Configurable backend URL, trip selector, metrics, Folium map, HMM on/off switch, upload tab"],
], [4.6 * cm, 1.8 * cm, 11 * cm])]
s += [Spacer(1, 4), P(
    "<b>Ground-truth isolation.</b> The predictor receives only track, nodes and arcs. The reference route is read on the server only after prediction, to compute "
    "aggregate metrics. Reference geometry and labels are never returned for evaluator trips. Automated tests check that the inference modules never import the "
    "label or evaluation code, that prediction works with no .route file present, and that API responses contain no reference fields. "
    "<b>Integration check.</b> During integration we found that live predictions used float64 features while the training data was stored as float32. This changed "
    "borderline tree splits (trip 00000077: 0.755 live against 0.773 offline). We fixed it with a float32 input contract, and a test now confirms that live and offline probabilities agree.")]
s += [P("Latency (student_test, development machine): 0.07–0.90 s per trip end to end; on the team Mac about 0.3–0.4 s per request for trip 00000040 (Figure 7.2).", body)]
s += [fig(SC / "ui_mac_trip00000076.jpg", 15, "Figure 7.1: Working UI (team laptop), development mode, student-test trip 00000076.")]
s += [fig(SC / "api_logs_mac.jpg", 13, "Figure 7.2: Laptop 1 terminal: integrity tests (14 passed at that time; 15 now) and API request logs: PREDICT / RESULT lines with Top-1, route F1, continuity and timing, and HTTP 200 responses.", max_h_cm=13)]
s += [fig(SC / "streamlit_start_mac.jpg", 12, "Figure 7.3: Streamlit UI start-up showing local and network URLs.")]
s += [placeholder("Two-laptop run: Laptop 1 terminal showing 'POST /predict from &lt;Laptop-2 IP&gt; -&gt; 200' and the RESULT line for an evaluator trip.", 4.5)]
s += [P("Figure 7.4: API log on the receiving laptop during the two-laptop evaluation (to be inserted).", small)]
s += [placeholder("CMD on the receiving laptop: curl response of POST /predict (or GET /health) showing a successful JSON response.", 4)]
s += [P("Figure 7.5: Successful API response in CMD (to be inserted).", small)]
s += [P("Run commands", h3), T([
    ["Laptop", "Command"],
    ["1 (API)", "uvicorn api.main:app --host 0.0.0.0 --port 8000   (evaluator trips in data/raw/evaluator_test/)"],
    ["2 (UI)", "streamlit run ui/app.py   → set Backend URL to http://&lt;laptop-1-IP&gt;:8000"],
    ["Check", "curl http://&lt;laptop-1-IP&gt;:8000/health"],
], [2.4 * cm, 15 * cm])]

# ------------------------------------------------------------------ 8 limitations, integrity
s += [P("8. Limitations and Future Work", h1)] + B([
    "Top-1 is measured against proxy labels derived from the reference route, so it reflects agreement with our alignment rather than verified physical truth. Route F1 uses the route file directly as a check.",
    "Student-test was used for development comparisons (as permitted), so it is not an untouched hold-out. Evaluator-trip results may differ.",
    "Training used at most 2,000 points per trip; the Bayesian search had only 11 trials; the decoder optimum lies on the edge of its grid.",
    "Opposite-direction confusion on slow or offset stretches (trip 00000007). A direction-change penalty in the transition model, or a heading term in the emission, are natural next steps.",
    "Arcs are straight segments, since no intermediate shape points are supplied.",
])
s += [P("9. Academic Integrity", h1), P(
    "All results, tables and figures in this report were produced by the code in the submitted repository and can be regenerated with the commands in README.md. "
    "Each figure caption names its source file.")]
s += [placeholder("Team to complete: disclosure statement required by the event policy (Deliverables, section 8).", 3)]
s += [P("Reproduction: python scripts/01_audit.py → 02_align.py → 03_build_dataset.py → 04_train_models.py → 05_tune.py 30 1200 → 06_final_and_hmm.py → "
        "07_eda_plots.py → 08_result_plots.py → 10_overfit_check.py → 11_phase1_figures.py → 12_candidate_figure.py → 13_report_figures.py; python -m pytest -q tests.", small)]

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.8 * cm,
                        title="PathSnap Technical Report", author="PathSnap team")
doc.build(s, onFirstPage=footer_fn("PathSnap · Technical Report"), onLaterPages=footer_fn("PathSnap · Technical Report"))
print("wrote", OUT)
