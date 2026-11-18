"""Stage C1: Bayesian hyperparameter optimisation (Optuna TPE) of the selected model.

Objective (defined before running): maximise mean observation-level Top-1 accuracy
(proxy labels) over the SAME 5 trip-grouped folds used in Stage B. Candidate macro F1
and log loss are recorded per trial as secondary attributes.
Evaluator data is never touched (it is not even present in this repository).
Usage: python scripts/05_tune.py [n_trials] [timeout_s]
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pathsnap.features import FEATURES  # noqa: E402
from pathsnap.models import MODEL_SPECS, SEED  # noqa: E402
from pathsnap.expdata import load_split, aligned_counts, subsample_obs  # noqa: E402
from pathsnap.evaluate import candidate_metrics, classifier_top1  # noqa: E402

N_TRIALS = int(sys.argv[1]) if len(sys.argv) > 1 else 25
TIMEOUT = int(sys.argv[2]) if len(sys.argv) > 2 else 1200
OUT = ROOT / "results" / "tuning"; OUT.mkdir(parents=True, exist_ok=True)

train = load_split("train"); train = train[train.label_arc >= 0]
tr_sub = subsample_obs(train)
al = aligned_counts("train")
fa = pd.read_csv(ROOT / "results" / "models" / "fold_assignment.csv", dtype={"trip_id": str}).set_index("trip_id").fold.to_dict()

SEARCH_SPACE = {
    "learning_rate": "log-uniform [0.02, 0.3]",
    "max_leaf_nodes": "int [15, 127]",
    "min_samples_leaf": "log-int [10, 300]",
    "l2_regularization": "log-uniform [1e-4, 10]",
    "max_features": "uniform [0.4, 1.0]",
    "class_weight": "{balanced, None}",
    "fixed": "max_iter=500 with early stopping (loss, 10% val, patience 20)",
}
(OUT / "search_space.json").write_text(json.dumps(SEARCH_SPACE, indent=2))


def cv_eval(params):
    rows = []
    for k in range(5):
        trn = tr_sub[tr_sub.trip_id.map(fa) != k]
        val = train[train.trip_id.map(fa) == k]
        m = HistGradientBoostingClassifier(random_state=SEED, **params).fit(trn[FEATURES], trn.y)
        p = m.predict_proba(val[FEATURES])[:, 1]
        pr = classifier_top1(val, p)
        lab = val.groupby(["trip_id", "obs"], sort=False).label_arc.first().reset_index()
        pr = pr.merge(lab, on=["trip_id", "obs"])
        top1 = (pr.pred_arc == pr.label_arc).sum() / sum(al[t] for t in set(val.trip_id))
        rows.append(dict(top1=top1, **candidate_metrics(val.y.values, p)))
    return pd.DataFrame(rows)


def objective(trial):
    params = dict(
        learning_rate=trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
        max_leaf_nodes=trial.suggest_int("max_leaf_nodes", 15, 127),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 10, 300, log=True),
        l2_regularization=trial.suggest_float("l2_regularization", 1e-4, 10, log=True),
        max_features=trial.suggest_float("max_features", 0.4, 1.0),
        class_weight=trial.suggest_categorical("class_weight", ["balanced", None]),
        max_iter=500, early_stopping=True, scoring="loss", validation_fraction=0.1, n_iter_no_change=20,
    )
    t0 = time.time()
    r = cv_eval(params)
    trial.set_user_attr("cv_macro_f1", float(r.cand_macro_f1.mean()))
    trial.set_user_attr("cv_log_loss", float(r.log_loss.mean()))
    trial.set_user_attr("cv_top1_std", float(r.top1.std()))
    trial.set_user_attr("secs", time.time() - t0)
    return float(r.top1.mean())


study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=6),
                            study_name="pathsnap_hgb", storage=f"sqlite:///{OUT / 'optuna_hgb.db'}", load_if_exists=True)
# trial 0 = the untuned Stage-B configuration, so the search starts from the baseline
base = {k: v for k, v in MODEL_SPECS["hgb"]["params"].items() if k in ("learning_rate", "max_leaf_nodes", "min_samples_leaf", "l2_regularization", "class_weight")}
base["l2_regularization"] = 1e-4; base["max_features"] = 1.0
if len(study.trials) == 0:
    study.enqueue_trial(base)
t0 = time.time()
study.optimize(objective, n_trials=N_TRIALS, timeout=TIMEOUT)
study.trials_dataframe().to_csv(OUT / "optuna_trials.csv", index=False)
best = dict(study.best_params)
best.update(max_iter=500, early_stopping=True, scoring="loss", validation_fraction=0.1, n_iter_no_change=20)
(OUT / "best_params.json").write_text(json.dumps(dict(best_value_cv_top1=study.best_value, params=best,
                                                     n_trials=len(study.trials), wall_s=time.time() - t0), indent=2))
print("best", study.best_value, best)
