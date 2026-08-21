"""
Supervised baselines.

These are the numbers MuleNet gets compared against, and they are deliberately
not strawmen -- each one gets a proper stratified CV search. They also make the
label-availability argument concrete: they need confirmed labels, MuleNet does
not.

Resampling is a step *inside* the pipeline, not something done to the training
set beforehand. Oversampling before the CV split puts synthetic copies of the
same positive into both the train and the validation fold, and the
cross-validated score walks up to 1.000 while the test score does not. That is
exactly what this file did in an earlier revision, and the 1.000 in the log is
what gave it away.
"""

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

# n_iter and the grid sizes are kept small on purpose: this has to finish in a
# few minutes on a two-core laptop, and the baselines are a reference point,
# not the contribution.
SEARCH_SPACE = {
    "logreg": (
        LogisticRegression(max_iter=2000, class_weight="balanced"),
        {"clf__C": np.logspace(-3, 2, 12)},
    ),
    "rf": (
        RandomForestClassifier(class_weight="balanced_subsample", n_jobs=1),
        {
            "clf__n_estimators": [120, 200],
            "clf__max_depth": [None, 10, 18],
            "clf__min_samples_leaf": [1, 2, 5, 10],
            "clf__max_features": ["sqrt", 0.3, 0.5],
        },
    ),
    "hgb": (
        HistGradientBoostingClassifier(),
        {
            "clf__learning_rate": [0.03, 0.06, 0.1, 0.2],
            "clf__max_depth": [None, 4, 6, 10],
            "clf__max_leaf_nodes": [15, 31, 63],
            "clf__l2_regularization": [0.0, 0.1, 1.0],
            "clf__min_samples_leaf": [10, 20, 40],
        },
    ),
}


def _sampler(cfg, y):
    mode = cfg.preprocess.resample
    if mode == "smote":
        k = int(min(5, max(1, int(np.sum(y)) - 1)))
        return SMOTE(random_state=cfg.preprocess.seed, k_neighbors=k)
    if mode == "undersample":
        return RandomUnderSampler(random_state=cfg.preprocess.seed)
    if mode == "none":
        return "passthrough"
    raise ValueError(f"unknown resample mode {mode}")


def build_pipeline(name, cfg, y):
    est, _ = SEARCH_SPACE[name]
    return ImbPipeline([("resample", _sampler(cfg, y)), ("clf", est)])


def tune(name, X, y, cfg, n_iter=6):
    _, space = SEARCH_SPACE[name]
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=cfg.preprocess.seed)
    search = RandomizedSearchCV(
        build_pipeline(name, cfg, y),
        space,
        n_iter=n_iter,
        scoring="average_precision",
        cv=cv,
        random_state=cfg.preprocess.seed,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X, y)
    params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
    return search.best_estimator_, params, float(search.best_score_)


def run_all(X, y, tr, te, cfg, names=("logreg", "rf", "hgb")):
    out = {}
    for name in names:
        est, params, cv_ap = tune(name, X[tr], y[tr], cfg)
        out[name] = {
            "estimator": est,
            "params": params,
            "cv_pr_auc": cv_ap,
            "test_scores": est.predict_proba(X[te])[:, 1],
        }
    return out


def importances(est, columns, top=20):
    clf = est.named_steps["clf"] if hasattr(est, "named_steps") else est
    if hasattr(clf, "feature_importances_"):
        v = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        v = np.abs(clf.coef_).ravel()
    else:
        return pd.DataFrame(columns=["feature", "importance"])
    s = pd.Series(v, index=columns).sort_values(ascending=False).head(top)
    return s.rename("importance").rename_axis("feature").reset_index()
