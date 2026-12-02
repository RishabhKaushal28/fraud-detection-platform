"""
Model zoo: every classifier we want to compare in Module 2.
Each entry has a name, a family (used for graph colours) and the model itself.
Optional libraries (XGBoost, LightGBM, CatBoost) are skipped with a warning
if they are not installed, so the script never crashes because of them.
"""

from dataclasses import dataclass
from typing import Any, Optional

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None


@dataclass
class ModelSpec:
    name: str
    family: str
    estimator: Any
    max_train_rows: Optional[int] = None  # cap for slow models (KNN, Gradient Boosting)


def scaled(model):
    """Wrap a model with StandardScaler (needed by distance/gradient-based models)."""
    return make_pipeline(StandardScaler(), model)


def get_model_zoo(seed: int = 42):
    zoo = [
        # ---------------- Linear models ----------------
        ModelSpec("Logistic Regression", "Linear",
                  scaled(LogisticRegression(max_iter=1000, random_state=seed))),
        ModelSpec("Ridge Classifier", "Linear",
                  scaled(RidgeClassifier(random_state=seed))),
        ModelSpec("Linear SVM (SGD)", "Linear",
                  scaled(SGDClassifier(loss="hinge", alpha=1e-4, max_iter=1000,
                                       tol=1e-3, random_state=seed))),
        ModelSpec("Linear Discriminant Analysis", "Linear",
                  LinearDiscriminantAnalysis()),
        # ---------------- Probabilistic / instance-based ----------------
        ModelSpec("Gaussian Naive Bayes", "Probabilistic", GaussianNB()),
        ModelSpec("K-Nearest Neighbors", "Instance-based",
                  scaled(KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
                  max_train_rows=50_000),
        # ---------------- Trees and bagging ensembles ----------------
        ModelSpec("Decision Tree", "Single tree",
                  DecisionTreeClassifier(min_samples_leaf=2, random_state=seed)),
        ModelSpec("Random Forest", "Bagging ensemble",
                  RandomForestClassifier(n_estimators=100, min_samples_leaf=2,
                                         n_jobs=-1, random_state=seed)),
        ModelSpec("Extra Trees", "Bagging ensemble",
                  ExtraTreesClassifier(n_estimators=100, min_samples_leaf=2,
                                       n_jobs=-1, random_state=seed)),
        ModelSpec("Bagging (Decision Trees)", "Bagging ensemble",
                  BaggingClassifier(n_estimators=20, n_jobs=-1, random_state=seed)),
        # ---------------- Boosting ----------------
        ModelSpec("AdaBoost", "Boosting",
                  AdaBoostClassifier(n_estimators=50, random_state=seed)),
        ModelSpec("Gradient Boosting", "Boosting",
                  GradientBoostingClassifier(n_estimators=100, max_depth=3,
                                             random_state=seed),
                  max_train_rows=100_000),
        ModelSpec("HistGradient Boosting", "Boosting",
                  HistGradientBoostingClassifier(max_iter=200, random_state=seed)),
        # ---------------- Neural network ----------------
        ModelSpec("Neural Network (MLP)", "Neural network",
                  scaled(MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True,
                                       max_iter=100, n_iter_no_change=5,
                                       random_state=seed))),
    ]

    if XGBClassifier is not None:
        zoo.append(ModelSpec(
            "XGBoost", "Boosting",
            XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                          subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                          eval_metric="aucpr", n_jobs=-1, random_state=seed)))
    else:
        print("WARNING: xgboost not installed -> XGBoost skipped (pip install xgboost)")

    if LGBMClassifier is not None:
        zoo.append(ModelSpec(
            "LightGBM", "Boosting",
            LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63,
                           subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                           random_state=seed, verbose=-1)))
    else:
        print("WARNING: lightgbm not installed -> LightGBM skipped (pip install lightgbm)")

    if CatBoostClassifier is not None:
        zoo.append(ModelSpec(
            "CatBoost", "Boosting",
            CatBoostClassifier(iterations=300, depth=6, learning_rate=0.1,
                               verbose=0, thread_count=-1, random_seed=seed)))
    else:
        print("WARNING: catboost not installed -> CatBoost skipped (optional)")

    return zoo
