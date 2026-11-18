"""Build report/PathSnap_Phase1_Preprocessing_Features.pdf from saved result files."""
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = ROOT / "report" / "PathSnap_Phase1_Preprocessing_Features.pdf"

F = "/usr/share/fonts/truetype/dejavu/"
pdfmetrics.registerFont(TTFont("DV", F + "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DV-B", F + "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DV-I", F + "DejaVuSans-Oblique.ttf"))
pdfmetrics.registerFont(TTFont("DVM", F + "DejaVuSansMono.ttf"))
from reportlab.pdfbase.pdfmetrics import registerFontFamily  # noqa: E402
registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-B")

ss = getSampleStyleSheet()
BLUE = colors.HexColor("#1f4e79")
body = ParagraphStyle("b", parent=ss["Normal"], fontName="DV", fontSize=9.5, leading=13.5, spaceAfter=5)
small = ParagraphStyle("s", parent=body, fontSize=8, leading=10.5)
cell = ParagraphStyle("c", parent=body, fontSize=7.8, leading=9.6, spaceAfter=0)
cellb = ParagraphStyle("cb", parent=cell, fontName="DV-B", textColor=colors.white)
h1 = ParagraphStyle("h1", parent=body, fontName="DV-B", fontSize=14, leading=18, textColor=BLUE, spaceBefore=10, spaceAfter=6, keepWithNext=1)
h2 = ParagraphStyle("h2", parent=body, fontName="DV-B", fontSize=11, leading=14, textColor=BLUE, spaceBefore=8, spaceAfter=4, keepWithNext=1)
title = ParagraphStyle("t", parent=body, fontName="DV-B", fontSize=20, leading=25, alignment=TA_CENTER, textColor=BLUE)
sub = ParagraphStyle("st", parent=body, fontSize=11, leading=15, alignment=TA_CENTER)
cap = ParagraphStyle("cap", parent=small, fontName="DV-I", alignment=TA_CENTER, spaceAfter=8)
bul = ParagraphStyle("bul", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=2)


def P(t, s=body):
    return Paragraph(t, s)


def B(items):
    return [Paragraph(i, bul, bulletText="•") for i in items]


def T(rows, widths, header=True, zebra=True):
    data = [[Paragraph(str(c), cellb if (header and r == 0) else cell) for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#b0b7c3")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
          ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), BLUE))
    if zebra:
        for r in range(1, len(rows)):
            if r % 2 == 0:
                st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#eef2f7")))
    t.setStyle(TableStyle(st))
    return t


def fig(path, width_cm, caption):
    from PIL import Image as PI
    w, h = PI.open(path).size
    W = width_cm * cm
    return KeepTogether([Image(str(path), width=W, height=W * h / w), P(caption, cap)])


def footer(c, d):
    c.saveState(); c.setFont("DV", 7.5); c.setFillColor(colors.grey)
    c.drawString(1.8 * cm, 1.1 * cm, "PathSnap · Phase 1: preprocessing, feature extraction and feature engineering")
    c.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"Page {d.page}")
    c.restoreState()


aud = json.loads((R / "audit" / "audit_summary.json").read_text())
al = pd.read_csv(R / "audit" / "alignment_summary.csv", dtype={"trip_id": str})
cs = pd.read_csv(R / "audit" / "candidate_stats.csv", dtype={"trip_id": str})
imp = pd.read_csv(R / "models" / "permutation_importance.csv").sort_values("importance_mean", ascending=False)
tr_, te_ = aud["train"], aud["student_test"]

s = []
s += [Spacer(1, 1.2 * cm), P("PathSnap: Distributed Map-Matching &amp; Route Reconstruction", title), Spacer(1, 4),
      P("Phase 1: Data Preprocessing, Feature Extraction and Feature Engineering", sub),
      P("UE24CS352A Machine Learning Hackathon · PES University · 18 November 2026", sub),
      P("Team: ____________________________", sub), Spacer(1, 10)]

s += [P("Summary", h2), P(
    "Each GPS observation has to be matched to the directed road segment (arc) the vehicle was on. We treat this as "
    "<b>candidate ranking</b>. For every GPS point we retrieve the nearby road segments (candidates), describe each "
    "point–candidate pair with 24 engineered features, and later train a binary classifier to estimate "
    "<i>P(candidate is the correct segment)</i>. The HMM/Viterbi stage then turns these scores into a connected route. "
    "This document covers everything before model training: how the raw data was understood and preprocessed, "
    "how per-observation training labels were derived, how candidates are extracted, and which features were engineered and why. "
    "All numbers come from our scripts' output files in the <font face='DVM'>results/</font> folder.")]

s += [P("Pipeline", h2), T([
    ["Step", "What happens", "Code"],
    ["1. Load & validate", "Read .track/.nodes/.arcs (.route only for labels); schema, ID and timestamp checks", "io.py, 01_audit.py"],
    ["2. Project", "Per-trip local metric projection (lon/lat → metres)", "geo.py"],
    ["3. Road graph", "Directed arcs, lengths, bearings, degrees, canonical IDs, KD-tree index", "graph.py"],
    ["4. Proxy labels", "Align the .route arc sequence to GPS points (training/evaluation only)", "align.py, 02_align.py"],
    ["5. Candidates", "Adaptive-radius search for nearby arcs, at most 12 per point", "candidates.py"],
    ["6. Features", "24 features per (point, candidate) pair", "features.py, 03_build_dataset.py"],
    ["7. Dataset", "Parquet tables + labels, trip-grouped folds, float32 contract", "expdata.py"],
], [3.2 * cm, 9.6 * cm, 4.6 * cm])]

# ---------------- 1. dataset
s += [P("1. Dataset understanding", h1), P(
    "The data is organised by trip; each trip folder holds four whitespace-separated text files with no header. "
    "We checked every file of every trip rather than assuming a format.")]
s += [T([
    ["File", "Columns (verified)", "Meaning"],
    [".track", "longitude, latitude, timestamp (s)", "Noisy GPS observations of one vehicle trip"],
    [".nodes", "longitude, latitude (row index = node_id)", "Road-network junctions / shape points"],
    [".arcs", "from_node_id, to_node_id (row index = arc_id)", "Directed road segments between nodes"],
    [".route", "arc_id per line, chronological", "Reference sequence of arcs traversed"],
], [2.2 * cm, 6.6 * cm, 8.6 * cm])]
s += [Spacer(1, 6), P(
    "<b>Key finding:</b> <font face='DVM'>.route</font> is <b>not</b> one label per GPS point. For example, train trip 00000001 has "
    "1,315 GPS observations but only 525 route entries, because a vehicle passes several points on a long arc and can skip a "
    "short arc between two 1-second samples. The two files therefore cannot be paired row by row (see section 3).")]
s += [P("1.1 Dataset inventory (from the audit of all 90 supplied trips)", h2), T([
    ["Quantity", "Train", "Student test"],
    ["Trips", tr_["trips"], te_["trips"]],
    ["GPS observations (total)", f"{tr_['obs_total']:,}", f"{te_['obs_total']:,}"],
    ["Observations per trip (min / median / max)", f"{tr_['obs_min']} / {tr_['obs_median']:.0f} / {tr_['obs_max']:,}", f"{te_['obs_min']} / {te_['obs_median']:.0f} / {te_['obs_max']:,}"],
    ["Reference-route entries (total)", f"{tr_['route_entries_total']:,}", f"{te_['route_entries_total']:,}"],
    ["Road-network arcs per trip (median)", f"{tr_['arcs_median']:,.0f}", f"{te_['arcs_median']:,.0f}"],
    ["Steps sampled at exactly 1 s (trip mean)", f"{tr_['frac_dt_1s_mean']:.1%}", f"{te_['frac_dt_1s_mean']:.1%}"],
    ["Gaps longer than 30 s / longest gap", f"{tr_['gaps_gt30s']} / {tr_['max_gap_s']:,.0f} s", f"{te_['gaps_gt30s']} / {te_['max_gap_s']:,.0f} s"],
    ["Missing (NaN) values", tr_["nan_values"], te_["nan_values"]],
    ["Trips with non-increasing timestamps", tr_["non_monotonic_trips"], te_["non_monotonic_trips"]],
    ["Arcs with a reverse twin (two-way roads)", f"{tr_['frac_arcs_with_reverse_mean']:.1%}", f"{te_['frac_arcs_with_reverse_mean']:.1%}"],
    ["Duplicate (from, to) arcs", f"{tr_['dup_arcs']:,}", te_["dup_arcs"]],
    ["Trips whose route has a discontinuity", tr_["trips_with_route_breaks"], te_["trips_with_route_breaks"]],
    ["Trips whose route repeats arcs (loops)", tr_["trips_with_repeated_route_arcs"], te_["trips_with_repeated_route_arcs"]],
    ["Longitude range / latitude range", f"{tr_['lon_range'][0]:.0f} to {tr_['lon_range'][1]:.0f} / {tr_['lat_range'][0]:.0f} to {tr_['lat_range'][1]:.0f}",
     f"{te_['lon_range'][0]:.0f} to {te_['lon_range'][1]:.0f} / {te_['lat_range'][0]:.0f} to {te_['lat_range'][1]:.0f}"],
], [8.4 * cm, 4.5 * cm, 4.5 * cm])]
s += [P("Source: results/audit/audit_summary.json, trip_audit.csv. The evaluator-testing partition is not in the supplied data "
        "and was never used.", small)]
s += [fig(R / "plots" / "eda_trip_distributions.png", 17, "Figure 1: Observations per trip, road-network size and share of 1-second sampling steps (train and student_test).")]
s += [fig(R / "plots" / "eda_trip_locations.png", 11, "Figure 2: Trip centroids. Trips come from about 89 locations worldwide, which drives the per-trip projection choice (section 2.2).")]
s += [fig(R / "plots" / "eda_dt_hist.png", 9, "Figure 3: Sampling interval between consecutive GPS points (log scale, clipped at 60 s).")]

# ---------------- 2. preprocessing
s += [P("2. Preprocessing", h1)]
s += [P("2.1 Loading and validation", h2)] + B([
    "Each file is parsed with an explicit column count; a wrong number of columns raises an error (the same checks protect the API upload endpoint).",
    "All arc endpoints and all route arc IDs were checked to lie inside the node / arc ranges: all valid in both partitions.",
    "No missing values and no out-of-order timestamps were found, so <b>no rows were dropped or imputed</b>. Dropping points would also "
    "break the one-prediction-per-observation requirement, so anomalies are handled inside features and decoding instead.",
    "<b>The original node and arc IDs are preserved everywhere</b> (row index = ID). A test checks that the graph's arcs equal the raw file row by row.",
])
s += [P("2.2 Coordinates and distances", h2), P(
    "Longitude/latitude are angles, so Euclidean distance in degrees is wrong (1° of longitude shrinks with latitude). "
    "Because trips are spread worldwide, a single projection would distort distant trips. We therefore build a "
    "<b>separate local equirectangular projection for every trip</b>, centred on that trip's median GPS position: "
    "x = R·Δlon·cos(lat<sub>0</sub>), y = R·Δlat (R = 6,371,008.8 m). Nodes and GPS points of a trip are projected with the same transform, "
    f"so every distance, heading and length below is in metres. Checked against the haversine formula on every GPS step, the maximum error is "
    f"<b>{tr_['proj_max_err_m']:.2f} m</b> (train) and {te_['proj_max_err_m']:.2f} m (student_test), far below GPS noise (median about 4.7 m).")]
s += [P("2.3 Road-graph construction", h2)] + B([
    "<b>Directed arcs.</b> About 92% of arcs have a reverse twin, meaning a two-way road is stored as two arcs in opposite directions; one-way roads have one arc. "
    "We keep direction, since the correct answer includes travel direction.",
    "<b>Per-arc geometry:</b> start/end point in metres, length, bearing (0° = north, clockwise).",
    "<b>Degrees:</b> out-degree and in-degree of every node (used as features and by the decoder).",
    f"<b>Canonical arc IDs.</b> {tr_['dup_arcs']:,} train arcs (128 in student_test) share the same (from, to) pair as another arc and are geometrically identical. "
    "Each arc maps to the smallest arc ID with the same endpoints. Candidates are de-duplicated on this ID and evaluation treats such arcs as equivalent; "
    "otherwise identical arcs would compete as different classes.",
    "<b>Spatial index.</b> Every arc is sampled every 8 m and the sample points go into a KD-tree (scipy cKDTree), so nearby-segment lookups are fast "
    "even for the largest network (307,392 arcs). Exact point-to-segment distance is then computed for each hit.",
])
s += [P("2.4 Time gaps, stationary points and noisy headings", h2)] + B([
    f"<b>Gaps.</b> {tr_['gaps_gt30s']} train gaps exceed 30 s (the largest is 153,064 s, about 42 hours, in trip 00000090). Context features never look across a gap "
    "longer than 30 s (they fall back to the point's own value), and time-step features are capped at 600 s so extreme gaps cannot dominate.",
    "<b>Stationary or slow points.</b> 357 train steps move less than 0.5 m and 6 steps have identical coordinates. The GPS heading is computed from the "
    "<i>central</i> displacement (point i−1 to i+1); if that is under 3 m the heading is marked invalid (heading_valid = 0, neutral fill values). "
    "This affects 4.0% of train observations.",
    "<b>Duplicate coordinates</b> are kept; they get a zero-length step, which the 3 m rule already handles.",
])
s += [P("2.5 Data-quality issues in the reference routes", h2)] + B([
    f"{tr_['trips_with_route_breaks']} train trips and 1 student-test trip contain a discontinuity (consecutive route arcs that do not share a node).",
    f"{tr_['trips_with_repeated_route_arcs']} train trips traverse some arcs more than once (loops), so the same arc can be correct at two different times.",
    "Some routes cover only part of the GPS track: total route length divided by GPS path length is 0.13 for trip 00000033, 0.14 for 00000002 and 0.19 for 00000054.",
    "We treat the routes as <b>reference information, not error-free ground truth</b> (as the dataset guide advises), and handle these cases explicitly in section 3.",
])

# ---------------- 3. labels
s += [P("3. Deriving per-observation labels from the route (alignment)", h1), P(
    "Training a candidate classifier needs one correct arc per GPS observation, but the dataset supplies only the route as an arc sequence and no "
    "official alignment. A naive rule such as \"any candidate that appears anywhere in the route is correct\" is wrong: it marks several "
    "candidates correct at road crossings and ignores the order of travel. We therefore built a <b>reference-constrained, order-aware alignment</b> "
    "(align.py). It is used only to create training/evaluation labels and is never imported by the prediction pipeline (enforced by an automated test).")]
s += B([
    "<b>States are route positions</b> j = 0…len(route)−1, not arc IDs, so an arc that is traversed twice gives two distinct states.",
    "For each GPS point, the allowed states are route positions whose arc lies within 50 m (found via a KD-tree over the route arcs).",
    "Cost of assigning point i to position j = d<super>2</super>/(2·10<super>2</super>) + |Δs<sub>route</sub> − Δs<sub>GPS</sub>| / 20, where d is the point-to-arc distance in metres, "
    "Δs<sub>route</sub> is the distance moved along the route since the previous point, and Δs<sub>GPS</sub> is the GPS path length over the same interval.",
    "<b>Order constraint:</b> j can never decrease. The vehicle cannot move backwards through the route.",
    "Dynamic programming with backpointers gives the minimum-cost assignment. Points with no route arc within 50 m are left <b>unaligned</b> "
    "(the route does not cover them). They are counted separately, not silently treated as correct or dropped.",
])
c_tr, c_te = cs[cs.partition == "train"], cs[cs.partition == "student_test"]
a_tr, a_te = al[al.partition == "train"], al[al.partition == "student_test"]
s += [Spacer(1, 4), T([
    ["Alignment result", "Train", "Student test"],
    ["Observations", f"{a_tr.n_obs.sum():,}", f"{a_te.n_obs.sum():,}"],
    ["Observations with a proxy label", f"{c_tr.n_aligned.sum():,} ({c_tr.n_aligned.sum() / a_tr.n_obs.sum():.1%})", f"{c_te.n_aligned.sum():,} ({c_te.n_aligned.sum() / a_te.n_obs.sum():.1%})"],
    ["Coverage, mean per trip", f"{a_tr.aligned_frac.mean():.1%}", f"{a_te.aligned_frac.mean():.1%}"],
    ["Median GPS-to-aligned-arc distance", f"{a_tr.dist_median.median():.1f} m", f"{a_te.dist_median.median():.1f} m"],
    ["Trips with < 80% coverage", int((a_tr.aligned_frac < 0.8).sum()), int((a_te.aligned_frac < 0.8).sum())],
], [7.4 * cm, 5 * cm, 5 * cm])]
s += [Spacer(1, 4), P(
    "The lower train coverage comes almost entirely from the partial routes noted in section 2.5 (trip 00000054: 12.8% aligned, 00000033: 41%). "
    "In 6 train trips the alignment chain had to restart, producing 1 to 4 backward steps. We call the result <b>proxy labels</b>: they reflect agreement with the "
    "supplied route, not independently verified truth. For that reason we also report route-level metrics that use the route file directly.")]
s += [fig(R / "plots" / "eda_alignment_candidates.png", 15.5, "Figure 4: Left: proxy-label coverage per trip. Right: candidate miss rate per trip (section 4).")]

# ---------------- 4. candidates
s += [PageBreak(), P("4. Feature extraction step 1: candidate generation", h1), P(
    "For each GPS point we retrieve the road segments it could belong to (candidates.py). This uses only track, nodes and arcs, "
    "so it runs identically during training and live prediction.")]
s += B([
    "<b>Adaptive radius:</b> search within 50 m; if nothing is found, widen to 100 m, then 200 m (fallback). Radius 50 m covers the GPS noise "
    "(95th-percentile alignment distance is about 12–19 m) while keeping candidate lists short.",
    "<b>Exact geometry:</b> each hit is projected onto the arc's segment, giving the perpendicular distance and the projection position t ∈ [0, 1] "
    "(not just distance to the nearest node).",
    "<b>De-duplication</b> on canonical arc ID, then keep the <b>12 nearest</b> (bounded cost for the classifier and decoder).",
    "Both directions of a two-way road are kept as separate candidates; direction features (section 5) separate them.",
])
s += [Spacer(1, 4), T([
    ["Candidate statistic", "Train", "Student test"],
    ["Mean candidates per observation", f"{c_tr.mean_cands.mean():.2f}", f"{c_te.mean_cands.mean():.2f}"],
    ["Observations needing the 100 m fallback", f"{c_tr.fallback_100.sum():,}", f"{c_te.fallback_100.sum():,}"],
    ["Observations needing the 200 m fallback", f"{c_tr.fallback_200.sum():,}", f"{c_te.fallback_200.sum():,}"],
    ["Observations with no candidate within 200 m", f"{c_tr.no_candidates.sum():,}", f"{c_te.no_candidates.sum():,}"],
    ["Candidate miss rate (proxy arc not among the candidates)", f"{c_tr.cand_miss.sum() / c_tr.n_aligned.sum():.2%}", f"{c_te.cand_miss.sum() / c_te.n_aligned.sum():.2%}"],
    ["Candidate rows (point–arc pairs)", "1,427,234", "147,062"],
], [9.4 * cm, 4 * cm, 4 * cm])]
s += [P("Source: results/audit/candidate_stats.csv. Candidate misses are kept in the evaluation denominator (counted as wrong), never removed.", small)]
s += [fig(R / "plots" / "phase1_candidates.png", 17, "Figure 5: Train trip 00000001. Right: one observation (star), its 50 m search circle and its 12 directed candidate arcs; dotted lines are the perpendicular projections used for the distance and position features.")]

# ---------------- 5. features
s += [PageBreak(), P("5. Feature engineering: 24 candidate features", h1), P(
    "Every row describes one (GPS point, candidate arc) pair. The features were designed to answer the questions a person would ask when snapping a "
    "point by hand: <i>Is the road close? Is it the closest one? Does it point the way the car is moving? Do the neighbouring points agree? "
    "Is the car actually moving along it?</i> Raw arc and node IDs are <b>never</b> used as features, because IDs are local to each trip's graph and carry no "
    "transferable meaning.")]
rows = [["Group", "Feature", "Definition", "Why it helps"],
        ["Distance", "dist", "Perpendicular point-to-segment distance (m)", "Correct road is usually within GPS noise"],
        ["", "rank", "Distance rank among the point's candidates (0 = nearest)", "Relative closeness, scale-free"],
        ["", "dist_minus_min", "dist − nearest candidate's dist (m)", "How much worse than the best alternative"],
        ["", "dist_ratio_min", "(dist + 1) / (min dist + 1)", "Relative closeness robust to noisy areas"],
        ["", "n_cand", "Number of candidates of this point", "Dense junctions are harder"],
        ["", "radius", "Search radius used (50/100/200 m)", "Flags fallback points"],
        ["Geometry", "t", "Projection position on the segment, 0 = start, 1 = end", "Points near ends are ambiguous (junctions)"],
        ["", "overshoot_m", "Distance by which the projection falls beyond the segment ends (m)", "Point lies past the arc: likely the next arc"],
        ["", "seg_len", "Segment length (m)", "Long arcs collect many points"],
        ["Direction", "heading_valid", "1 if central GPS displacement ≥ 3 m", "Tells the model when heading is trustworthy"],
        ["", "cos_hd", "cos(GPS heading − arc bearing), 0 if invalid", "+1 same direction, −1 opposite twin"],
        ["", "abs_hd_deg", "|heading difference| in degrees (circular, 0–180), 90 if invalid", "Same signal, linear scale"],
        ["Kinematics", "speed_mps", "Central displacement / central time difference", "Context for heading reliability"],
        ["", "dt_prev, dt_next", "Time to previous / next point (s, capped 600)", "Marks gaps and irregular sampling"],
        ["", "disp_c", "Central displacement (m)", "Small value → stationary, heading unreliable"],
        ["Graph", "out_deg_to", "Out-degree of the arc's end node", "Junction structure"],
        ["", "in_deg_from", "In-degree of the arc's start node", "Junction structure"],
        ["", "has_reverse", "1 if a reverse twin exists (two-way road)", "Direction ambiguity indicator"],
        ["Temporal context", "d_prev, d_next", "Distance of the previous / next GPS point to the same arc", "Neighbours on the same road confirm it"],
        ["", "d_ctx_mean", "Mean distance of points i−2…i+2 to this arc (no look across gaps > 30 s)", "Smooths single-point noise"],
        ["", "prog_m", "(t of next point − t of previous point) × length (m, signed)", "Positive = moving along the arc's direction"],
        ["", "prog_ratio", "prog_m / central displacement", "Normalised along-arc progress"]]
s += [T(rows, [2.4 * cm, 2.9 * cm, 6.6 * cm, 5.5 * cm])]
s += [P("Implementation: src/pathsnap/features.py (build_features, obs_kinematics). All angles use circular differences; all lengths are metres in the trip's local projection.", small)]

s += [P("5.1 Do the features separate correct from incorrect candidates?", h2), P(
    "Figure 6 compares feature distributions for correct and incorrect candidates on a 300,000-row sample of the <b>train</b> partition. "
    "Correct candidates are concentrated at small distance, small heading difference, small neighbour distance and progress ratio near +1. "
    "The heading panel shows the main difficulty: many incorrect candidates sit near 180°, the opposite-direction twin of the correct road. "
    "Only direction-aware features (cos_hd, prog_m) can separate those twins, because both twins are at the same distance.")]
s += [fig(R / "plots" / "phase1_feature_distributions.png", 17, "Figure 6: Train partition, correct (green) vs incorrect (red) candidates for six engineered features.")]
top = imp.head(8)
s += [P("5.2 Which features does the trained model rely on?", h2), P(
    "We measured permutation importance for the final tuned HistGradientBoosting model on the <b>student-test</b> partition: each feature is shuffled "
    "(3 repeats) and the increase in candidate-level log loss is recorded. A larger increase means the model relies on the feature more.")]
s += [T([["Rank", "Feature", "Δ log loss (mean ± sd)"]] +
        [[i + 1, r.feature, f"{r.importance_mean:.4f} ± {r.importance_std:.4f}"] for i, r in enumerate(top.itertuples())],
        [1.5 * cm, 4 * cm, 5 * cm])]
s += [Spacer(1, 4), P(
    "The engineered <b>along-arc progress (prog_m)</b> and <b>temporal-context distance (d_ctx_mean)</b> matter most, ahead of the raw distance. "
    "This supports the design choice of adding sequence context and direction instead of relying on proximity alone. "
    "Several features (speed, dt_prev/next, radius, heading_valid, prog_ratio) show near-zero importance here. That is partly because correlated features "
    "share credit under permutation (prog_ratio overlaps with prog_m, abs_hd_deg with cos_hd), and partly because fallbacks and gaps are rare in student-test. "
    "We kept them because they describe the rare cases (long gaps, stationary vehicles) that the evaluator trips may contain.")]
s += [fig(R / "plots" / "phase1_permutation_importance.png", 10, "Figure 7: Permutation importance of all 24 features (final model, student-test). Source: results/models/permutation_importance.csv.")]

# ---------------- 6. dataset
s += [P("6. Model-ready dataset and leakage controls", h1), T([
    ["Item", "Value"],
    ["Training table", "1,427,234 candidate rows from 208,309 observations of 80 trips (data/features/train.parquet)"],
    ["Rows with a proxy label (used for training)", "1,318,879; positive (correct-candidate) rate 14.0%"],
    ["Student-test table", "147,062 candidate rows (147,002 labelled; positive rate 13.0%)"],
    ["Class imbalance", "About 1 correct per 7 candidates; handled with class weighting where supported and by evaluating per-observation Top-1, not raw accuracy"],
    ["CPU-budget subsample for fitting", "At most 2,000 observations per training trip (uniform stride): 753,219 rows; validation and test use all rows"],
    ["Cross-validation", "5 folds grouped by trip (16 trips each); every observation and candidate of a trip is in the same fold (results/models/fold_assignment.csv)"],
    ["Learned preprocessing", "StandardScaler (logistic regression / naive Bayes only) is fitted inside each training fold through a pipeline"],
    ["Numeric type contract", "Features are stored and fed to models as float32 (model_input()); an automated test checks that live API probabilities match the offline ones"],
], [5.2 * cm, 12.2 * cm])]
s += [P("6.1 How leakage is prevented", h2)] + B([
    "The predictor receives <b>only</b> track, nodes and arcs. The .route file is read only by the alignment (labels) and evaluation modules. "
    "An automated test inspects the inference modules' imports and runs a prediction with the .route file absent.",
    "No feature uses the label, the route or any future information from other trips; temporal context uses only neighbouring GPS points of the same trip.",
    "Folds are split by trip, so no trip contributes to both training and validation (test: no trip overlap across folds).",
    "Student-test was used only for development comparisons; the evaluator partition was never available or used.",
])
s += [P("7. Assumptions and limitations", h1)] + B([
    "Arcs are modelled as straight segments between their nodes, since no intermediate shape points are supplied.",
    "Proxy labels depend on the alignment parameters (50 m radius, σ = 10 m, β = 20 m). They are defensible, but they are not ground truth.",
    "Points not covered by the reference route (mostly 3 train trips) have no label. They are excluded from training and from labelled metrics, and their count is reported.",
    "The 50/100/200 m radii and the limit of 12 candidates were chosen from the audit statistics, not tuned. The 0.6% train candidate-miss rate is a ceiling on achievable accuracy.",
    "Heading is unreliable for slow vehicles; such points rely on distance and context features, which is the main source of opposite-direction errors seen later.",
])
s += [P("8. Code map", h1), T([
    ["Script / module", "Role"],
    ["scripts/01_audit.py", "Audit of all trips → results/audit/trip_audit.csv, audit_summary.json"],
    ["scripts/02_align.py · src/pathsnap/align.py", "Proxy labels → data/labels/, alignment_summary.csv"],
    ["scripts/03_build_dataset.py · candidates.py · features.py", "Candidates + 24 features → data/features/*.parquet, candidate_stats.csv"],
    ["src/pathsnap/geo.py · graph.py · io.py", "Projection, directed graph, spatial index, file loading"],
    ["scripts/07_eda_plots.py · 11_phase1_figures.py · 12_candidate_figure.py", "Figures 1–7 and the Folium EDA maps (results/maps/)"],
    ["tests/test_pipeline.py", "Leakage, ID-mapping, unit, fold and API checks"],
], [8 * cm, 9.4 * cm])]

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.8 * cm,
                        title="PathSnap Phase 1: Preprocessing, Feature Extraction and Feature Engineering", author="PathSnap team")
doc.build(s, onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT)
