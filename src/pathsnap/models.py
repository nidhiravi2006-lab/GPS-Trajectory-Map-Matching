"""Model zoo: the five candidate-correctness classifiers compared in Stage B."""
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42

MODEL_SPECS = {
    "logreg": dict(family="Linear / probabilistic",
                   params=dict(C=1.0, class_weight="balanced", max_iter=2000),
                   make=lambda p: make_pipeline(StandardScaler(), LogisticRegression(random_state=SEED, **p))),
    "gnb": dict(family="Probabilistic (generative)",
                params=dict(var_smoothing=1e-9),
                make=lambda p: make_pipeline(StandardScaler(), GaussianNB(**p))),
    "dtree": dict(family="Tree-based",
                  params=dict(max_depth=12, min_samples_leaf=50, class_weight="balanced"),
                  make=lambda p: DecisionTreeClassifier(random_state=SEED, **p)),
    "rf": dict(family="Ensemble (bagging)",
               params=dict(n_estimators=150, max_depth=16, min_samples_leaf=20, max_features="sqrt",
                           class_weight="balanced_subsample", n_jobs=-1),
               make=lambda p: RandomForestClassifier(random_state=SEED, **p)),
    "hgb": dict(family="Boosting",
                params=dict(max_iter=300, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=20,
                            l2_regularization=0.0, class_weight="balanced", early_stopping=True,
                            scoring="loss", validation_fraction=0.1, n_iter_no_change=20),
                make=lambda p: HistGradientBoostingClassifier(random_state=SEED, **p)),
}
