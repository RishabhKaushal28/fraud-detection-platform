"""
Helpers for Module 4: turn raw model scores into honest probabilities,
and measure how honest they are.

Three options are compared:
  none      - use the model's raw score as it is
  platt     - Platt scaling (a small logistic regression on the score)
  isotonic  - isotonic regression (a flexible step-shaped curve)
"""

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

EPS = 1e-6
METHODS = ("none", "platt", "isotonic")
# Fraud is rare, so we use uneven bins that zoom in on the low-probability region.
BIN_EDGES = np.array([0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0001])


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrator(method, raw, y):
    """Learn the mapping from raw score to real fraud probability."""
    if method == "none":
        return None
    if method == "platt":
        return LogisticRegression(C=1e6, max_iter=1000).fit(_logit(raw), y)
    if method == "isotonic":
        return IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(raw, y)
    raise ValueError(f"Unknown calibration method: {method}")


def apply_calibrator(method, obj, raw):
    """Convert raw scores into calibrated probabilities."""
    raw = np.asarray(raw, dtype=float)
    if method == "none":
        return raw
    if method == "platt":
        return obj.predict_proba(_logit(raw))[:, 1]
    if method == "isotonic":
        return obj.predict(raw)
    raise ValueError(f"Unknown calibration method: {method}")


def reliability_table(y, p):
    """For each probability bin: how many rows, average prediction, real fraud rate."""
    y, p = np.asarray(y), np.asarray(p)
    which = np.digitize(p, BIN_EDGES) - 1
    rows = []
    for b in range(len(BIN_EDGES) - 1):
        m = which == b
        if m.sum() == 0:
            continue
        rows.append({"count": int(m.sum()), "mean_pred": float(p[m].mean()),
                     "obs_rate": float(y[m].mean())})
    return rows


def calibration_metrics(y, p):
    """Brier score and log loss (lower = better) plus expected calibration error."""
    y, p = np.asarray(y), np.asarray(p)
    rows = reliability_table(y, p)
    ece = sum(r["count"] / len(y) * abs(r["mean_pred"] - r["obs_rate"]) for r in rows)
    return {
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1])),
        "ece": float(ece),
        "mean_predicted": float(p.mean()),
        "actual_fraud_rate": float(y.mean()),
    }
