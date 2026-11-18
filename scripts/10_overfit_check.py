"""Train (in-sample) vs CV vs student_test scores per model -> overfitting evidence.
Output: results/models/overfit_check.csv"""
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pathsnap.features import FEATURES  # noqa: E402
from pathsnap.expdata import load_split, subsample_obs  # noqa: E402
from pathsnap.evaluate import candidate_metrics, classifier_top1  # noqa: E402

tr = load_split("train"); tr = subsample_obs(tr[tr.label_arc >= 0])
cmp_ = pd.read_csv(ROOT / "results" / "models" / "model_comparison.csv").set_index("model")
tv = pd.read_csv(ROOT / "results" / "tuning" / "tuned_vs_untuned.csv").set_index("model")
rows = []
for name in ["logreg", "gnb", "dtree", "rf", "hgb", "hgb_tuned"]:
    m = joblib.load(ROOT / "artifacts" / "models" / f"{name}.joblib")
    p = m.predict_proba(tr[FEATURES])[:, 1]
    cm = candidate_metrics(tr.y.values, p)
    pr = classifier_top1(tr, p).merge(tr.groupby(["trip_id", "obs"]).label_arc.first().reset_index(), on=["trip_id", "obs"])
    top1 = float((pr.pred_arc == pr.label_arc).mean())
    if name in cmp_.index:
        c = cmp_.loc[name]; cvf, cvt, tt, tf = c.cv_macro_f1_mean, c.cv_top1_mean, c.test_top1, c.test_cand_macro_f1
    else:
        c = tv.loc[name]; cvf, cvt, tt, tf = c.cv_macro_f1, c.cv_top1, c.test_top1, c.test_macro_f1
    rows.append(dict(model=name, train_macro_f1=cm["cand_macro_f1"], cv_macro_f1=cvf, test_macro_f1=tf,
                     train_top1=top1, cv_top1=cvt, test_top1=tt, train_log_loss=cm["log_loss"],
                     gap_train_minus_cv_macro_f1=cm["cand_macro_f1"] - cvf))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(ROOT / "results" / "models" / "overfit_check.csv", index=False)
