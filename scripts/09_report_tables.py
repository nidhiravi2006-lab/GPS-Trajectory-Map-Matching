"""Generate markdown tables for the report directly from result files (no hand-typed numbers).
Output: report/tables.md"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
out = []


def md(df, floatfmt=4):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].round(floatfmt)
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


aud = json.loads((R / "audit" / "audit_summary.json").read_text())
out.append("## T1. Dataset inventory (results/audit/audit_summary.json)\n")
keys = ["trips", "obs_total", "obs_min", "obs_median", "obs_max", "route_entries_total", "nodes_median", "arcs_median",
        "frac_dt_1s_mean", "gaps_gt30s", "max_gap_s", "nan_values", "non_monotonic_trips", "trips_with_route_breaks",
        "trips_with_repeated_route_arcs", "dup_arcs", "frac_arcs_with_reverse_mean", "proj_max_err_m"]
out.append(md(pd.DataFrame({p: [aud[p][k] for k in keys] for p in aud}, index=keys).reset_index().rename(columns={"index": "quantity"})))

al = pd.read_csv(R / "audit" / "alignment_summary.csv", dtype={"trip_id": str})
cs = pd.read_csv(R / "audit" / "candidate_stats.csv", dtype={"trip_id": str})
rows = []
for p in ["train", "student_test"]:
    a, c = al[al.partition == p], cs[cs.partition == p]
    rows.append(dict(partition=p, obs=int(a.n_obs.sum()), proxy_labelled_obs=int(c.n_aligned.sum()),
                     coverage_obs_weighted=float(c.n_aligned.sum() / a.n_obs.sum()), coverage_trip_mean=float(a.aligned_frac.mean()),
                     median_align_dist_m=float(a.dist_median.median()), mean_candidates=float(c.mean_cands.mean()),
                     obs_without_candidates=int(c.no_candidates.sum()), fallback_100m=int(c.fallback_100.sum()), fallback_200m=int(c.fallback_200.sum()),
                     candidate_miss_rate=float(c.cand_miss.sum() / c.n_aligned.sum())))
out.append("\n\n## T2. Proxy-label alignment and candidate generation\n")
out.append(md(pd.DataFrame(rows)))

m = pd.read_csv(R / "models" / "model_comparison.csv")
out.append("\n\n## T3. Five-model comparison (5-fold trip-grouped CV on 80 train trips; student_test = 10 trips, classifier only)\n")
cols = ["model", "family", "cv_macro_f1_mean", "cv_macro_f1_std", "cv_top1_mean", "cv_logloss_mean", "test_top1", "test_cand_accuracy",
        "test_cand_precision", "test_cand_recall", "test_cand_macro_f1", "test_log_loss", "test_continuity_trip_mean",
        "test_route_f1_trip_mean", "fit_s", "infer_ms_per_1k_obs"]
out.append(md(m[cols]))
out.append("\n\nConfigurations:\n")
for _, r in m.iterrows():
    out.append(f"- **{r.model}**: `{r.config}`")

tv = pd.read_csv(R / "tuning" / "tuned_vs_untuned.csv")
out.append("\n\n## T4. Untuned vs tuned HistGradientBoosting (identical folds and metrics)\n")
out.append(md(tv.drop(columns=["params"])))
bp = json.loads((R / "tuning" / "best_params.json").read_text())
out.append(f"\n\nOptuna TPE: {bp['n_trials']} trials, {bp['wall_s']/60:.1f} min wall time, objective = mean grouped-CV observation Top-1. Best params: `{json.dumps(bp['params'])}`")
out.append(f"\nSearch space: `{(R / 'tuning' / 'search_space.json').read_text()}`")

g = pd.read_csv(R / "hmm" / "decoder_grid_train_oof.csv")
out.append("\n\n## T5. Decoder grid on 30 training trips using out-of-fold probabilities\n")
out.append(md(g))
s = json.loads((R / "hmm" / "summary.json").read_text())
out.append(f"\nClassifier-only OOF Top-1 on the same 30 trips: {s['classifier_only_top1_on_tuning_trips']:.4f}")

h = pd.read_csv(R / "hmm" / "student_test_clf_vs_hmm.csv", dtype={"trip_id": str})
out.append("\n\n## T6. Classifier-only vs classifier+HMM on student_test (per trip)\n")
out.append(md(h[["trip_id", "n_obs", "n_aligned", "clf_top1", "hmm_top1", "clf_continuity", "hmm_continuity", "clf_breaks", "hmm_breaks",
                 "clf_route_precision", "hmm_route_precision", "clf_route_recall", "hmm_route_recall", "clf_route_f1", "hmm_route_f1",
                 "hmm_restarts", "hmm_fixed", "hmm_broke", "hmm_s"]]))
agg = {k: v for k, v in s.items() if isinstance(v, float)}
out.append("\n\nAggregates:\n")
out.append(md(pd.DataFrame(list(agg.items()), columns=["metric", "value"])))
(ROOT / "report" / "tables.md").write_text("\n".join(out) + "\n")
print("wrote report/tables.md")
