"""
Module 3: SHAP explainability.

Loads the best model saved by Module 2 and explains its decisions:
  - which features matter overall (global explanation)
  - why individual transactions were scored the way they were (local explanation)
  - whether the explanation is stable (a check that none of the papers we reviewed did)

Run from the project root:
    python src/explain/shap_explain.py --n-samples 100     (timing test)
    python src/explain/shap_explain.py --n-samples 300     (real run)
"""

import argparse
import copy
import json
import os
import sys
import time

# Make "from src...." imports work when running this file directly.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

try:
    import shap
except ImportError:
    raise SystemExit("The 'shap' library is not installed. Run:  pip install shap")

from src.explain import shap_plots as sp

MODEL_PATH = "models/best_model.joblib"
INFO_PATH = "models/best_model_info.json"
VALID_PATH = "data/processed/calibration.csv"
TABLE_DIR = "reports/tables"
SEED = 42

# Models that SHAP's fast TreeExplainer can handle.
TREE_MODELS = ("ExtraTreesClassifier", "RandomForestClassifier", "DecisionTreeClassifier",
               "GradientBoostingClassifier", "XGBClassifier", "LGBMClassifier",
               "CatBoostClassifier")
# For these, base value + sum of SHAP values should equal the predicted probability exactly.
ADDITIVE_MODELS = ("ExtraTreesClassifier", "RandomForestClassifier", "DecisionTreeClassifier")


def fraud_class_values(sv):
    """Different shap versions return different shapes; always give (rows, features) for 'fraud'."""
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return sv


def fraud_base_value(expected_value):
    ev = np.atleast_1d(np.asarray(expected_value, dtype=float))
    return float(ev[1] if len(ev) > 1 else ev[0])


def compute_shap(explainer, X, chunk=50):
    """Compute SHAP values in small chunks so we can show progress and time left."""
    parts, t0 = [], time.perf_counter()
    for start in range(0, len(X), chunk):
        part = explainer.shap_values(X.iloc[start:start + chunk], check_additivity=False)
        parts.append(fraud_class_values(part))
        done = min(start + chunk, len(X))
        elapsed = time.perf_counter() - t0
        left = elapsed / done * (len(X) - done)
        print(f"  explained {done}/{len(X)} transactions | {elapsed:.0f}s elapsed | ~{left:.0f}s left")
    return np.vstack(parts)


def stability_check(shap_global, features, seed=SEED):
    """Do two random halves of the data agree on which features matter?"""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(shap_global))
    half = len(order) // 2
    a = np.abs(shap_global[order[:half]]).mean(axis=0)
    b = np.abs(shap_global[order[half:]]).mean(axis=0)
    rho, _ = spearmanr(a, b)
    top_a = set(np.argsort(a)[::-1][:10])
    top_b = set(np.argsort(b)[::-1][:10])
    return {"spearman_rank_correlation": float(rho),
            "top10_overlap": int(len(top_a & top_b)),
            "rows_per_half": int(half)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-samples", type=int, default=300,
                        help="how many validation transactions to explain (all fraud + random legit)")
    parser.add_argument("--chunk", type=int, default=50, help="rows explained per progress step")
    parser.add_argument("--max-trees", type=int, default=None,
                        help="only explain the first N trees of a forest (speed-up if SHAP is too slow)")
    args = parser.parse_args()

    for path in (MODEL_PATH, INFO_PATH, VALID_PATH):
        if not os.path.exists(path):
            raise FileNotFoundError(f"'{path}' not found. Finish Module 1 and Module 2 first "
                                    "(run train_compare.py WITHOUT --fast).")

    with open(INFO_PATH) as f:
        info = json.load(f)
    features = info["features"]
    df = pd.read_csv(VALID_PATH)
    X_val = df[features]
    y_val = df["Class"].to_numpy()

    model = joblib.load(MODEL_PATH)
    model_type = type(model).__name__
    print(f"Best model from Module 2: {info['best_model']} ({model_type})")
    if model_type not in TREE_MODELS:
        raise SystemExit(f"\nThe saved model is {model_type}, which this SHAP script cannot explain "
                         "quickly. Tell me which model won and we will adapt Module 3.")

    if args.max_trees and hasattr(model, "estimators_") and args.max_trees < len(model.estimators_):
        total = len(model.estimators_)
        model = copy.copy(model)
        model.estimators_ = model.estimators_[:args.max_trees]
        model.n_estimators = args.max_trees
        print(f"SPEED-UP: explaining the first {args.max_trees} of {total} trees.")

    # ---- score everything, then choose which transactions to explain ----
    scores_all = model.predict_proba(X_val)[:, 1]
    fraud_idx = np.where(y_val == 1)[0]
    legit_idx = np.where(y_val == 0)[0]
    rng = np.random.default_rng(SEED)
    n_legit = min(max(args.n_samples - len(fraud_idx), 50), len(legit_idx))
    global_idx = np.concatenate([fraud_idx, rng.choice(legit_idx, size=n_legit, replace=False)])
    # the legitimate transaction the model found most suspicious (closest to a false alarm)
    false_alarm_idx = legit_idx[np.argmax(scores_all[legit_idx])]
    explain_idx = np.unique(np.concatenate([global_idx, [false_alarm_idx]]))

    X_explain = X_val.iloc[explain_idx].reset_index(drop=True)
    y_explain = y_val[explain_idx]
    is_global = np.isin(explain_idx, global_idx)
    print(f"Explaining {len(X_explain)} transactions "
          f"({int(y_explain.sum())} fraud, {int((y_explain == 0).sum())} legitimate)\n")

    # ---- compute SHAP values ----
    explainer = shap.TreeExplainer(model)
    base_value = fraud_base_value(explainer.expected_value)
    shap_all = compute_shap(explainer, X_explain, chunk=args.chunk)

    if model_type in ADDITIVE_MODELS:
        model_scores = model.predict_proba(X_explain)[:, 1]
        gap = np.max(np.abs(base_value + shap_all.sum(axis=1) - model_scores))
        print(f"\nSanity check: max |base + sum(SHAP) - model score| = {gap:.6f}  (should be close to 0)")

    # ---- global importance table ----
    shap_global = shap_all[is_global]
    X_global = X_explain[is_global].reset_index(drop=True)
    y_global = y_explain[is_global]
    mean_abs = np.abs(shap_global).mean(axis=0)
    importance = (pd.DataFrame({"feature": features, "mean_abs_shap": mean_abs})
                  .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
    importance["share_pct"] = 100 * importance["mean_abs_shap"] / importance["mean_abs_shap"].sum()
    importance.insert(0, "rank", importance.index + 1)
    os.makedirs(TABLE_DIR, exist_ok=True)
    importance.to_csv(f"{TABLE_DIR}/shap_feature_importance.csv", index=False)

    print("\n======== TOP 10 FEATURES (mean |SHAP|) ========")
    print(importance.head(10).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # ---- stability ----
    stab = stability_check(shap_global, features)
    with open(f"{TABLE_DIR}/shap_stability.json", "w") as f:
        json.dump(stab, f, indent=2)
    print("\n======== EXPLANATION STABILITY (two random halves) ========")
    print(f"Spearman rank correlation of feature importance: {stab['spearman_rank_correlation']:.3f}")
    print(f"Top-10 features in common: {stab['top10_overlap']} out of 10")

    # ---- pick four transactions to explain one by one ----
    fraud_scores = scores_all[fraud_idx]
    chosen = [
        ("Fraud case: highest score", fraud_idx[np.argmax(fraud_scores)]),
        ("Fraud case: typical (median) score",
         fraud_idx[np.argmin(np.abs(fraud_scores - np.median(fraud_scores)))]),
        ("Fraud case: lowest score (hardest to catch)", fraud_idx[np.argmin(fraud_scores)]),
        ("Legitimate case: highest score (closest to a false alarm)", false_alarm_idx),
    ]
    cases = [{"title": t, "pos": int(np.searchsorted(explain_idx, r)),
              "score": float(scores_all[r]), "y": int(y_val[r])} for t, r in chosen]

    # ---- graphs ----
    print("\nCreating graphs...")
    ranked = list(importance["feature"])
    sp.plot_global_importance(importance, len(X_global), int(y_global.sum()))
    sp.plot_beeswarm(shap_global, X_global, ranked)
    sp.plot_local_cases(cases, shap_all, X_explain, base_value)
    sp.plot_dependence(ranked[:3], shap_global, X_global, y_global)

    print(f"\nBase value (model's average fraud score): {base_value:.3f}")
    print(f"Saved table  -> {TABLE_DIR}/shap_feature_importance.csv")
    print(f"Saved check  -> {TABLE_DIR}/shap_stability.json")
    print("Module 3 complete.")


if __name__ == "__main__":
    main()
