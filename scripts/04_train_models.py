"""Stage B: train + compare five classifiers.
- 5-fold trip-grouped CV on the 80 training trips (fold map saved).
- Refit on all training trips, evaluate on the 10 student_test trips.
Outputs: results/models/*.csv|json, artifacts/models/<name>.joblib
Usage: python scripts/04_train_models.py [model ...]
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pathsnap.features import FEATURES  # noqa: E402
from pathsnap.models import MODEL_SPECS, SEED  # noqa: E402
from pathsnap.expdata import load_split, aligned_counts, subsample_obs, fold_assignment  # noqa: E402
from pathsnap.evaluate import candidate_metrics, classifier_top1, route_continuity, route_overlap  # noqa: E402
from pathsnap.io import load_inference_inputs, load_reference_route  # noqa: E402
from pathsnap.graph import build_graph  # noqa: E402

OUT = ROOT / "results" / "models"; OUT.mkdir(parents=True, exist_ok=True)
ART = ROOT / "artifacts" / "models"; ART.mkdir(parents=True, exist_ok=True)

names = sys.argv[1:] or list(MODEL_SPECS)
train = load_split("train"); train = train[train.label_arc >= 0]
test = load_split("student_test")
tr_sub = subsample_obs(train)
al_tr, al_te = aligned_counts("train"), aligned_counts("student_test")
fa = fold_assignment(sorted(al_tr))
pd.Series(fa, name="fold").rename_axis("trip_id").to_csv(OUT / "fold_assignment.csv")
assert all(len(set(fa[t] for t in [t])) == 1 for t in fa)
print("train rows", len(train), "subsample rows", len(tr_sub), "obs", tr_sub.groupby('trip_id').obs.nunique().sum(), flush=True)

# student-test graphs for continuity / route metrics
te_graphs = {}
for tid in sorted(al_te):
    T = load_inference_inputs(tid, "student_test")
    te_graphs[tid] = (build_graph(T.track, T.nodes, T.arcs), T.track[:, 2], load_reference_route(tid, "student_test"))


def top1_eval(df, p, al):
    pr = classifier_top1(df, p)
    lab = df.groupby(["trip_id", "obs"], sort=False).label_arc.first().reset_index()
    pr = pr.merge(lab, on=["trip_id", "obs"])
    pr["correct"] = (pr.pred_arc == pr.label_arc) & (pr.label_arc >= 0)
    per = pr.groupby("trip_id").correct.sum()
    trips = sorted(set(df.trip_id))
    per_trip = {t: float(per.get(t, 0)) / max(al[t], 1) for t in trips}
    pooled = float(sum(per.get(t, 0) for t in trips)) / sum(al[t] for t in trips)
    return pooled, per_trip, pr


summary, per_trip_rows, fold_rows = [], [], []
for name in names:
    spec = MODEL_SPECS[name]
    print(f"\n=== {name}", flush=True)
    cv = []
    for k in range(5):
        trn = tr_sub[tr_sub.trip_id.map(fa) != k]
        val = train[train.trip_id.map(fa) == k]
        assert not set(trn.trip_id) & set(val.trip_id), "trip leakage across folds"
        m = spec["make"](spec["params"])
        t0 = time.time(); m.fit(trn[FEATURES], trn.y); ft = time.time() - t0
        p = m.predict_proba(val[FEATURES])[:, 1]
        cm = candidate_metrics(val.y.values, p)
        t1, _, _ = top1_eval(val, p, al_tr)
        cv.append(dict(model=name, fold=k, top1=t1, fit_s=ft, **cm))
        print(cv[-1], flush=True)
    fold_rows += cv
    cvdf = pd.DataFrame(cv)
    # refit on all training trips (same subsample policy)
    m = spec["make"](spec["params"])
    t0 = time.time(); m.fit(tr_sub[FEATURES], tr_sub.y); fit_s = time.time() - t0
    joblib.dump(m, ART / f"{name}.joblib")
    t0 = time.time(); p = m.predict_proba(test[FEATURES])[:, 1]; inf_s = time.time() - t0
    tl = test[test.label_arc >= 0]
    cm = candidate_metrics(tl.y.values, p[test.label_arc.values >= 0])
    pooled, per_trip, pr = top1_eval(test, p, al_te)
    test[["trip_id", "obs", "arc", "label_arc", "y"]].assign(p=p).to_parquet(OUT / f"test_probs_{name}.parquet", index=False)
    conts, routes = [], []
    for tid, (G, t, ref) in te_graphs.items():
        n = len(t)
        pred = np.full(n, -1)
        g = pr[pr.trip_id == tid]
        pred[g.obs.values] = g.pred_arc.values
        c = route_continuity(G, pred, t)
        seq = pred[pred >= 0]; seq = seq[np.r_[True, seq[1:] != seq[:-1]]]
        ro = route_overlap(G, seq, ref)
        conts.append(c["continuity"]); routes.append(ro["route_f1"])
        per_trip_rows.append(dict(model=name, trip_id=tid, n_aligned=al_te[tid], top1=per_trip[tid], **c, **ro))
    hist = {}
    est = m[-1] if hasattr(m, "steps") else m
    if hasattr(est, "validation_score_"):
        hist = dict(train_loss=(-np.asarray(est.train_score_)).tolist(), val_loss=(-np.asarray(est.validation_score_)).tolist(), n_iter=int(est.n_iter_))
        (OUT / f"history_{name}.json").write_text(json.dumps(hist))
    row = dict(model=name, family=spec["family"], config=json.dumps(spec["params"]), seed=SEED,
               cv_macro_f1_mean=cvdf.cand_macro_f1.mean(), cv_macro_f1_std=cvdf.cand_macro_f1.std(),
               cv_top1_mean=cvdf.top1.mean(), cv_top1_std=cvdf.top1.std(), cv_logloss_mean=cvdf.log_loss.mean(),
               test_top1=pooled, test_top1_trip_mean=float(np.mean(list(per_trip.values()))),
               test_continuity_trip_mean=float(np.mean(conts)), test_route_f1_trip_mean=float(np.mean(routes)),
               **{f"test_{k}": v for k, v in cm.items()},
               train_rows=len(tr_sub), fit_s=fit_s, infer_s=inf_s, infer_ms_per_1k_obs=1e6 * inf_s / test.groupby(["trip_id", "obs"]).ngroups)
    summary.append(row)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k != "config"}, flush=True)

def merge_save(rows, path, keys):
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path, dtype={"trip_id": str})
        old = old[~old.model.isin(new.model.unique())]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)

merge_save(summary, OUT / "model_comparison.csv", ["model"])
merge_save(fold_rows, OUT / "cv_folds.csv", ["model", "fold"])
merge_save(per_trip_rows, OUT / "student_test_per_trip.csv", ["model", "trip_id"])
print(pd.read_csv(OUT / "model_comparison.csv")[["model", "cv_macro_f1_mean", "cv_top1_mean", "test_top1", "test_cand_macro_f1", "test_log_loss", "test_continuity_trip_mean", "test_route_f1_trip_mean", "fit_s", "infer_ms_per_1k_obs"]].round(4).to_string())
