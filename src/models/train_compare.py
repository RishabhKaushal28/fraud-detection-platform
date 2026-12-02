"""
Module 2: Train and compare many classifiers on the fraud dataset.

- Trains every model from model_zoo.py on data/processed/train.csv
- Evaluates each model on data/processed/calibration.csv (our "validation" split)
  so that the final test set stays untouched until the last module
- Saves a results table, 6 professional graphs, and the best model

Run from the project root:
    python src/models/train_compare.py --fast      (quick 3-5 minute dry run)
    python src/models/train_compare.py             (full run)
"""

import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime

# Make "from src...." imports work when running this file directly.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, f1_score,
    matthews_corrcoef, precision_recall_curve, precision_score,
    recall_score, roc_auc_score,
)

from src.models import compare_plots as cp
from src.models.model_zoo import get_model_zoo

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)

TRAIN_PATH = "data/processed/train.csv"
VALID_PATH = "data/processed/calibration.csv"
TABLE_DIR = "reports/tables"
MODEL_DIR = "models"
SEED = 42


def load_split(path):
    df = pd.read_csv(path)
    X = df.drop(columns=["Class"])
    y = df["Class"].to_numpy()
    return X, y


def get_scores(model, X):
    """Fraud score: probability if the model has one, else the decision function."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def bootstrap_ci(y, scores, n_boot, seed=SEED):
    """95% bootstrap confidence interval for PR-AUC."""
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].sum() == 0:
            continue
        vals.append(average_precision_score(y[idx], scores[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def compute_metrics(y, scores, y_pred):
    prec, rec, _ = precision_recall_curve(y, scores)
    f1_curve = 2 * prec * rec / (prec + rec + 1e-12)
    return {
        "pr_auc": average_precision_score(y, scores),
        "roc_auc": roc_auc_score(y, scores),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred, zero_division=0),
        "f1": f1_score(y, y_pred, zero_division=0),
        "best_f1": float(np.max(f1_curve)),
        "mcc": matthews_corrcoef(y, y_pred),
        "balanced_acc": balanced_accuracy_score(y, y_pred),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true",
                        help="train on 25%% of the training rows (quick test run)")
    parser.add_argument("--bootstrap", type=int, default=200,
                        help="number of bootstrap resamples for PR-AUC intervals")
    parser.add_argument("--top-k", type=int, default=5,
                        help="how many top models to show in curve plots")
    args = parser.parse_args()

    for path in (TRAIN_PATH, VALID_PATH):
        if not os.path.exists(path):
            raise FileNotFoundError(f"'{path}' not found. Run Module 1 first: "
                                    "python src/data/preprocess.py")

    X_train, y_train = load_split(TRAIN_PATH)
    X_val, y_val = load_split(VALID_PATH)
    features = list(X_train.columns)
    prevalence = float(y_val.mean())
    print(f"Train: {len(X_train):,} rows | Validation: {len(X_val):,} rows "
          f"({int(y_val.sum())} fraud, prevalence {prevalence:.4%})")
    if args.fast:
        print("FAST MODE: using 25% of training rows - for testing only.\n")

    zoo = get_model_zoo(SEED)
    print(f"Comparing {len(zoo)} models.\n")

    rows, score_dict, pred_dict = [], {}, {}
    best = {"pr_auc": -1.0, "name": None, "model": None, "family": None, "n_rows": 0}
    rng = np.random.default_rng(SEED)

    for i, spec in enumerate(zoo, 1):
        try:
            n_rows = len(X_train)
            cap = spec.max_train_rows
            if args.fast:
                cap = int(len(X_train) * 0.25) if cap is None else min(cap, int(len(X_train) * 0.25))
            idx = rng.choice(len(X_train), size=min(cap, n_rows), replace=False) if cap else None
            Xt = X_train.iloc[idx] if idx is not None else X_train
            yt = y_train[idx] if idx is not None else y_train

            t0 = time.perf_counter()
            spec.estimator.fit(Xt, yt)
            train_time = time.perf_counter() - t0

            t0 = time.perf_counter()
            scores = get_scores(spec.estimator, X_val)
            y_pred = spec.estimator.predict(X_val)
            predict_time = time.perf_counter() - t0

            m = compute_metrics(y_val, scores, y_pred)
            lo, hi = bootstrap_ci(y_val, scores, args.bootstrap)
            rows.append({"model": spec.name, "family": spec.family, **m,
                         "pr_auc_lo": lo, "pr_auc_hi": hi,
                         "train_time_s": train_time, "predict_time_s": predict_time,
                         "train_rows": len(Xt)})
            score_dict[spec.name] = scores
            pred_dict[spec.name] = y_pred

            print(f"[{i:>2}/{len(zoo)}] {spec.name:<30} PR-AUC={m['pr_auc']:.4f}  "
                  f"Recall={m['recall']:.3f}  train={train_time:6.1f}s")

            if m["pr_auc"] > best["pr_auc"]:
                best = {"pr_auc": m["pr_auc"], "name": spec.name, "model": spec.estimator,
                        "family": spec.family, "n_rows": len(Xt)}
        except Exception as exc:  # keep going if one model fails
            print(f"[{i:>2}/{len(zoo)}] {spec.name:<30} FAILED: {exc}")

    results = pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    results.insert(0, "rank", results.index + 1)
    os.makedirs(TABLE_DIR, exist_ok=True)
    results.to_csv(f"{TABLE_DIR}/model_comparison.csv", index=False)

    show = results[["rank", "model", "family", "pr_auc", "roc_auc", "precision",
                    "recall", "f1", "best_f1", "train_time_s"]]
    print("\n================ MODEL LEADERBOARD ================")
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nSaved table -> {TABLE_DIR}/model_comparison.csv")

    print("\nCreating graphs...")
    top_names = list(results["model"].head(args.top_k))
    cp.plot_leaderboard(results, prevalence, len(y_val), int(y_val.sum()))
    cp.plot_metrics_heatmap(results)
    cp.plot_pr_curves(top_names, y_val, score_dict, prevalence)
    cp.plot_roc_curves(top_names, y_val, score_dict)
    cp.plot_confusion_matrices(top_names[:4], y_val, pred_dict)
    cp.plot_speed_vs_accuracy(results)

    if args.fast:
        print("\nFast mode: best model NOT saved (run without --fast for the real run).")
    else:
        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(best["model"], f"{MODEL_DIR}/best_model.joblib", compress=3)
        info = {
            "best_model": best["name"], "family": best["family"],
            "validation_pr_auc": float(best["pr_auc"]),
            "features": features, "train_rows_used": int(best["n_rows"]),
            "selected_on": VALID_PATH, "created": datetime.now().isoformat(timespec="seconds"),
        }
        with open(f"{MODEL_DIR}/best_model_info.json", "w") as f:
            json.dump(info, f, indent=2)
        print(f"\nBest model: {best['name']} (PR-AUC {best['pr_auc']:.4f})")
        print(f"Saved -> {MODEL_DIR}/best_model.joblib and best_model_info.json")


if __name__ == "__main__":
    main()
