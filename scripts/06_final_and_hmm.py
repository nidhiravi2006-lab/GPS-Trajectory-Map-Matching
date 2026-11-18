"""Stage C2:
 1. Untuned vs tuned HGB on identical folds / metrics / student_test.
 2. Out-of-fold (OOF) probabilities on the 80 training trips for the final model.
 3. Decoder-parameter grid search on training trips using OOF probabilities only.
 4. Classifier-only vs classifier+HMM on student_test (per trip + aggregate).
 5. Save final inference artifacts (artifacts/final_model.json + model).
"""
import itertools
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pathsnap.features import FEATURES  # noqa: E402
from pathsnap.models import MODEL_SPECS, SEED  # noqa: E402
from pathsnap.expdata import load_split, aligned_counts, subsample_obs  # noqa: E402
from pathsnap.evaluate import candidate_metrics, classifier_top1, route_continuity, route_overlap  # noqa: E402
from pathsnap.io import load_inference_inputs, load_reference_route  # noqa: E402
from pathsnap.graph import build_graph  # noqa: E402
from pathsnap.hmm import HMMConfig, decode  # noqa: E402

OUT = ROOT / "results" / "hmm"; OUT.mkdir(parents=True, exist_ok=True)
TOUT = ROOT / "results" / "tuning"

train_all = load_split("train")
train = train_all[train_all.label_arc >= 0]
test = load_split("student_test")
tr_sub = subsample_obs(train)
al_tr, al_te = aligned_counts("train"), aligned_counts("student_test")
fa = pd.read_csv(ROOT / "results" / "models" / "fold_assignment.csv", dtype={"trip_id": str}).set_index("trip_id").fold.to_dict()

untuned = dict(MODEL_SPECS["hgb"]["params"])
best = json.loads((TOUT / "best_params.json").read_text())
tuned = best["params"]


def top1(df, p, al):
    pr = classifier_top1(df, p)
    lab = df.groupby(["trip_id", "obs"], sort=False).label_arc.first().reset_index()
    pr = pr.merge(lab, on=["trip_id", "obs"])
    return (pr.pred_arc == pr.label_arc).sum() / sum(al[t] for t in set(df.trip_id))


# ---------- 1. untuned vs tuned ----------
cmp_rows, oof = [], {}
for name, params in [("hgb_untuned", untuned), ("hgb_tuned", tuned)]:
    folds = []
    oof_p = np.full(len(train_all), np.nan)
    for k in range(5):
        trn = tr_sub[tr_sub.trip_id.map(fa) != k]
        vmask = (train_all.trip_id.map(fa) == k).values
        m = HistGradientBoostingClassifier(random_state=SEED, **params).fit(trn[FEATURES], trn.y)
        p_all = m.predict_proba(train_all.loc[vmask, FEATURES])[:, 1]
        oof_p[vmask] = p_all
        val = train_all[vmask]
        lm = (val.label_arc >= 0).values
        folds.append(dict(top1=top1(val[lm], p_all[lm], al_tr), **candidate_metrics(val.y.values[lm], p_all[lm])))
    oof[name] = oof_p
    f = pd.DataFrame(folds)
    t0 = time.time(); m = HistGradientBoostingClassifier(random_state=SEED, **params).fit(tr_sub[FEATURES], tr_sub.y); fit_s = time.time() - t0
    joblib.dump(m, ROOT / "artifacts" / "models" / f"{name}.joblib")
    t0 = time.time(); p = m.predict_proba(test[FEATURES])[:, 1]; inf_s = time.time() - t0
    lm = (test.label_arc >= 0).values
    cm = candidate_metrics(test.y.values[lm], p[lm])
    test_p = p
    test[["trip_id", "obs", "arc", "label_arc", "y"]].assign(p=p).to_parquet(OUT / f"test_probs_{name}.parquet", index=False)
    cmp_rows.append(dict(model=name, params=json.dumps(params), cv_macro_f1=f.cand_macro_f1.mean(), cv_macro_f1_std=f.cand_macro_f1.std(),
                         cv_top1=f.top1.mean(), cv_top1_std=f.top1.std(), cv_log_loss=f.log_loss.mean(),
                         test_top1=top1(test, p, al_te), test_macro_f1=cm["cand_macro_f1"], test_log_loss=cm["log_loss"],
                         fit_s=fit_s, infer_ms_per_1k_obs=1e6 * inf_s / test.groupby(["trip_id", "obs"]).ngroups, n_iter=int(m.n_iter_)))
    print(cmp_rows[-1], flush=True)
pd.DataFrame(cmp_rows).to_csv(TOUT / "tuned_vs_untuned.csv", index=False)
cmpdf = pd.DataFrame(cmp_rows).set_index("model")
FINAL = "hgb_tuned" if cmpdf.loc["hgb_tuned", "cv_top1"] >= cmpdf.loc["hgb_untuned", "cv_top1"] else "hgb_untuned"
print("final classifier:", FINAL)
train_all["p"] = oof[FINAL]
pd.DataFrame({"trip_id": train_all.trip_id, "obs": train_all.obs, "arc": train_all.arc, "p": train_all.p}).to_parquet(OUT / "train_oof_probs.parquet", index=False)

# ---------- 2/3. decoder grid on training trips (OOF probs) ----------
def run_trip(part, tid, df, cfg, al_lab=True):
    T = load_inference_inputs(tid, part)
    G = build_graph(T.track, T.nodes, T.arcs)
    xy = G.proj.fwd(T.track[:, :2]); t = T.track[:, 2]
    lab = np.load(ROOT / "data" / "labels" / part / f"{tid}.npz")["label_arc"]
    lab = np.where(lab >= 0, G.canon[np.maximum(lab, 0)], -1)
    return T, G, xy, t, lab


rng = np.random.RandomState(SEED)
tune_trips = sorted(rng.choice(sorted(al_tr), 30, replace=False))
cache = {tid: run_trip("train", tid, None, None) for tid in tune_trips}
grid = list(itertools.product([3.0, 6.0, 10.0, 20.0, 40.0], [0.5, 1.0, 2.0]))
grid_rows = []
for beta, w in grid:
    cfg = HMMConfig(beta=beta, w_emit=w)
    corr = tot = 0; t0 = time.time()
    for tid in tune_trips:
        T, G, xy, t, lab = cache[tid]
        g = train_all[train_all.trip_id == tid]
        r = decode(G, xy, t, g.obs.values, g.arc.values, g.t.values, g.p.values, cfg)
        al = lab >= 0
        corr += int((r.arc == lab)[al].sum()); tot += int(al.sum())
    grid_rows.append(dict(beta=beta, w_emit=w, train_oof_hmm_top1=corr / tot, secs=time.time() - t0))
    print(grid_rows[-1], flush=True)
gdf = pd.DataFrame(grid_rows); gdf.to_csv(OUT / "decoder_grid_train_oof.csv", index=False)
# classifier-only reference on the same trips
sub = train_all[train_all.trip_id.isin(tune_trips) & (train_all.label_arc >= 0)]
clf_tune = top1(sub, sub.p.values, al_tr)
bestrow = gdf.loc[gdf.train_oof_hmm_top1.idxmax()]
HCFG = HMMConfig(beta=float(bestrow.beta), w_emit=float(bestrow.w_emit))
print("classifier-only OOF top1 on tuning trips", clf_tune, "best decoder", HCFG)

# ---------- 4. student_test comparison ----------
test["p"] = pd.read_parquet(OUT / f"test_probs_{FINAL}.parquet").p.values
rows = []
for tid in sorted(al_te):
    T, G, xy, t, lab = run_trip("student_test", tid, None, None)
    ref = load_reference_route(tid, "student_test")
    g = test[test.trip_id == tid]
    b = g.sort_values(["obs", "p"], ascending=[True, False]).drop_duplicates("obs")
    clf = np.full(len(t), -1); clf[b.obs.values] = b.arc.values
    t0 = time.time(); r = decode(G, xy, t, g.obs.values, g.arc.values, g.t.values, g.p.values, HCFG); hmm_s = time.time() - t0
    al = lab >= 0
    seq = clf[clf >= 0]; seq = seq[np.r_[True, seq[1:] != seq[:-1]]]
    hseq = [a for s in r.route_segments for a in s]
    c1, c2 = route_continuity(G, clf, t), route_continuity(G, r.arc, t)
    o1, o2 = route_overlap(G, seq, ref), route_overlap(G, np.array(hseq), ref)
    rows.append(dict(trip_id=tid, n_obs=len(t), n_aligned=int(al.sum()),
                     clf_top1=float((clf == lab)[al].mean()), hmm_top1=float((r.arc == lab)[al].mean()),
                     clf_continuity=c1["continuity"], hmm_continuity=c2["continuity"],
                     clf_breaks=c1["n_breaks"], hmm_breaks=c2["n_breaks"],
                     clf_route_precision=o1["route_precision"], clf_route_recall=o1["route_recall"], clf_route_f1=o1["route_f1"],
                     hmm_route_precision=o2["route_precision"], hmm_route_recall=o2["route_recall"], hmm_route_f1=o2["route_f1"],
                     hmm_restarts=r.n_restarts, hmm_segments=len(r.route_segments), hmm_no_cand=sum(s == "no_candidates" for s in r.status),
                     changed_obs=int((clf != r.arc).sum()), hmm_fixed=int(((clf != lab) & (r.arc == lab) & al).sum()),
                     hmm_broke=int(((clf == lab) & (r.arc != lab) & al).sum()), hmm_s=hmm_s))
    print(rows[-1], flush=True)
df = pd.DataFrame(rows); df.to_csv(OUT / "student_test_clf_vs_hmm.csv", index=False)
w = df.n_aligned
agg = {"obs_weighted_clf_top1": float((df.clf_top1 * w).sum() / w.sum()), "obs_weighted_hmm_top1": float((df.hmm_top1 * w).sum() / w.sum())}
agg.update({f"trip_mean_{c}": float(df[c].mean()) for c in df.columns if c.startswith(("clf_", "hmm_")) and df[c].dtype != object})
agg.update(final_classifier=FINAL, decoder=HCFG.to_dict(), classifier_only_top1_on_tuning_trips=clf_tune, tuning_trips=tune_trips)
(OUT / "summary.json").write_text(json.dumps(agg, indent=2))
print(json.dumps(agg, indent=2))

# ---------- 5. artifacts ----------
meta = dict(model_name=FINAL, model_file=f"models/{FINAL}.joblib", features=FEATURES,
            candidates=dict(radii=[50, 100, 200], k_max=12), hmm=HCFG.to_dict(),
            classifier_params=tuned if FINAL == "hgb_tuned" else untuned, seed=SEED,
            trained_on="80 training trips (<=2000 obs/trip uniform-stride subsample), proxy labels from reference alignment")
(ROOT / "artifacts" / "final_model.json").write_text(json.dumps(meta, indent=2))
print("saved artifacts/final_model.json")
