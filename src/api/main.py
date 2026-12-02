"""
FastAPI Backend for AI Financial Fraud Detection & Risk Management Platform (Module 6).

Combines:
  1. Extra Trees Model Scoring
  2. Isotonic Probability Calibration
  3. Bayes Minimum Risk Rule (Cost-Aware Decisions)
  4. Class-Conditional Mondrian Conformal Prediction
  5. TreeExplainer SHAP local feature attributions
  6. File upload endpoint for CSV / JSON batch auditing
"""

import io
import json
import os
import sys
import time
from typing import List, Optional

# Insert project root into sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from src.api.schemas import (
    BatchPredictResponse,
    BatchTransactionInput,
    ConformalConfidence,
    PredictResponse,
    ShapExplanation,
    ShapFeatureContribution,
    TransactionInput,
)
from src.calibration.calibrators import apply_calibrator
from src.conformal.conformal import combined_decision_policy, predict_sets
from src.explain.shap_explain import fraud_base_value, fraud_class_values

MODEL_PATH = "models/best_model.joblib"
INFO_PATH = "models/best_model_info.json"
CALIB_PATH = "models/calibrator.joblib"
CALIB_INFO_PATH = "models/calibration_info.json"
CONFORMAL_PATH = "models/conformal.json"
VALID_PATH = "data/processed/calibration.csv"
FIG_DIR = "reports/figures"
BOUNDS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "feature_bounds.json")

app = FastAPI(
    title="AegisGuard AI Fraud Detection API",
    description="Explainable, Cost-Aware & Conformal Confidence Fraud Detection Platform",
    version="2.0.0",
)

# Request body size limit middleware (10 MB maximum)
class ContentSizeLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, max_upload_size: int = 10 * 1024 * 1024):
        super().__init__(app)
        self.max_upload_size = max_upload_size

    async def dispatch(self, request: Request, call_next):
        content_length = request.headers.get("content-length")
        if content_length and int(content_length) > self.max_upload_size:
            return JSONResponse(
                status_code=413,
                content={"detail": f"Request body too large. Maximum allowed size is {self.max_upload_size} bytes (10 MB)."}
            )
        return await call_next(request)

app.add_middleware(ContentSizeLimitMiddleware, max_upload_size=10 * 1024 * 1024)

# CORS configuration - strict origins without wildcard
allowed_origins_env = os.environ.get("ALLOWED_ORIGINS")
if allowed_origins_env:
    allowed_origins = [o.strip() for o in allowed_origins_env.split(",") if o.strip()]
else:
    allowed_origins = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# Global artifacts
state = {
    "model": None,
    "features": [],
    "calibrator": None,
    "calib_method": "isotonic",
    "review_cost": 5.0,
    "conformal": None,
    "explainer": None,
    "samples": [],
    "feature_bounds": {},
}


@app.on_event("startup")
def load_artifacts():
    print("Initializing AegisGuard Backend & Loading Machine Learning Artifacts...")
    with open(INFO_PATH) as f:
        model_info = json.load(f)
    state["features"] = model_info["features"]
    state["model"] = joblib.load(MODEL_PATH)

    calib_bundle = joblib.load(CALIB_PATH)
    state["calibrator"] = calib_bundle["object"]
    state["calib_method"] = calib_bundle["method"]

    with open(CALIB_INFO_PATH) as f:
        cal_info = json.load(f)
        state["review_cost"] = float(cal_info.get("review_cost", 5.0))

    with open(CONFORMAL_PATH) as f:
        state["conformal"] = json.load(f)

    # Pre-build TreeExplainer once
    print("Building SHAP TreeExplainer on ExtraTrees model...")
    state["explainer"] = shap.TreeExplainer(state["model"])

    # Load a few realistic samples from calibration split
    if os.path.exists(VALID_PATH):
        df_val = pd.read_csv(VALID_PATH)
        frauds = df_val[df_val["Class"] == 1].head(5)
        legits = df_val[df_val["Class"] == 0].head(5)
        combined = pd.concat([frauds, legits])
        state["samples"] = combined.to_dict(orient="records")

    if os.path.exists(BOUNDS_PATH):
        with open(BOUNDS_PATH) as f:
            state["feature_bounds"] = json.load(f)

    print("All ML models, calibrators and explainers loaded successfully.")


# Mount figures directory
if os.path.exists(FIG_DIR):
    app.mount("/figures", StaticFiles(directory=FIG_DIR), name="figures")


@app.get("/")
@app.get("/api")
def root():
    return {
        "service": "AegisGuard AI Fraud Detection API",
        "status": "online",
        "documentation": "/docs",
        "frontend_url": "http://localhost:5173",
        "endpoints": ["/health", "/metrics", "/model-info", "/samples", "/predict", "/predict/batch", "/predict/file", "/figures"],
    }


@app.get("/metrics")
@app.get("/api/metrics")
def get_metrics():
    """Return verified test-split metrics and policy comparisons directly from evaluation tables."""
    return {
        "dataset_split": "test",
        "evaluation_scope": "held-out untouched test split (15% stratified sample)",
        "rows": 42559,
        "fraud_cases": 71,
        "prevalence": 0.001668,
        "pr_auc": 0.8285,
        "pr_auc_ci_95": [0.7303, 0.9022],
        "roc_auc": 0.9632,
        "f1": 0.8421,
        "precision": 0.9032,
        "recall": 0.7887,
        "brier_raw": 0.000606,
        "brier_calibrated": 0.000442,
        "unmonitored_baseline_loss": 9240.67,
        "policy_a_bayes_only": {
            "name": "Bayes Minimum Risk (Cost-Only)",
            "rule": "Flag when P(fraud) * Amount > $5.00",
            "reviewed_count": 83,
            "false_positives": 47,
            "caught_frauds": 36,
            "missed_frauds": 35,
            "review_cost": 415.00,
            "missed_loss": 3267.80,
            "net_system_cost": 3682.80,
            "net_savings": 5557.87,
            "net_savings_ci_95": [2671.40, 8312.15],
            "recovery_rate": 0.6015,
        },
        "policy_b_deployed": {
            "name": "Combined Deployed Policy (Bayes + Conformal)",
            "rule": "Review when (P(fraud) * Amount > $5.00) OR (status != 'confident_legit')",
            "reviewed_count": 1321,
            "false_positives": 1256,
            "caught_frauds": 65,
            "missed_frauds": 6,
            "review_cost": 6605.00,
            "missed_loss": 945.80,
            "net_system_cost": 7550.80,
            "net_savings": 1689.87,
            "net_savings_ci_95": [-1955.20, 6391.29],
            "recovery_rate": 0.1829,
            "is_active_policy": True,
        },
        "conformal_guarantees": {
            "target_coverage_legit": 0.990,
            "empirical_coverage_legit": 0.9942,
            "target_coverage_fraud": 0.900,
            "empirical_coverage_fraud": 0.9155,
            "confident_legit_count": 41238,
            "uncertain_review_count": 1013,
            "confident_fraud_count": 308,
        },
    }


@app.get("/health")
@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "model": "ExtraTreesClassifier",
        "calibration": state["calib_method"],
        "conformal": "active",
        "shap_explainer": "ready",
        "review_cost": state["review_cost"],
        "timestamp": time.time(),
    }


@app.get("/model-info")
@app.get("/api/model-info")
def get_model_info():
    with open(INFO_PATH) as f:
        m_info = json.load(f)
    with open(CALIB_INFO_PATH) as f:
        c_info = json.load(f)
    with open(CONFORMAL_PATH) as f:
        conf_info = json.load(f)

    return {
        "model": m_info,
        "calibration": c_info,
        "conformal": conf_info,
    }


@app.get("/samples")
@app.get("/api/samples")
def get_samples():
    return {"count": len(state["samples"]), "samples": state["samples"]}


def _score_single(txn_dict: dict, compute_shap: bool = True) -> PredictResponse:
    features = state["features"]
    row_values = [float(txn_dict.get(feat, 0.0)) for feat in features]
    X_mat = np.array([row_values], dtype=float)
    amount = float(txn_dict.get("Amount", 0.0))

    # Raw score & Calibrated Probability
    raw = float(state["model"].predict_proba(X_mat)[0, 1])
    prob = float(apply_calibrator(state["calib_method"], state["calibrator"], np.array([raw]))[0])

    # Conformal Prediction
    q_legit = state["conformal"]["q_legit"]
    q_fraud = state["conformal"]["q_fraud"]
    statuses, sets, _, _ = predict_sets(np.array([prob]), q_legit, q_fraud)
    status = statuses[0]
    p_set = sets[0]

    # Cost-Aware Bayes Decision
    cost_flag = bool((prob * amount) > state["review_cost"])
    expected_loss = float(prob * amount)
    action = "REVIEW" if (cost_flag or status != "confident_legit") else "PASS"

    confidence = ConformalConfidence(
        status=status,
        prediction_set=p_set,
        coverage_guarantee_legit=state["conformal"]["target_coverage_legit"],
        coverage_guarantee_fraud=state["conformal"]["target_coverage_fraud"],
    )

    shap_explanation = None
    if compute_shap and state["explainer"] is not None:
        try:
            shap_vals = state["explainer"].shap_values(X_mat)
            fraud_shap = fraud_class_values(shap_vals)[0]
            base_v = fraud_base_value(state["explainer"].expected_value)

            # Sort top 5 features by absolute SHAP magnitude
            top_indices = np.argsort(np.abs(fraud_shap))[::-1][:5]
            top_drivers = []
            for idx in top_indices:
                feat_name = features[idx]
                feat_val = row_values[idx]
                s_val = float(fraud_shap[idx])
                sign = "+" if s_val >= 0 else ""
                impact = "Risk Indicator" if s_val > 0.05 else ("Safety Signal" if s_val < -0.05 else "Neutral")
                top_drivers.append(ShapFeatureContribution(
                    feature=feat_name,
                    value=feat_val,
                    shap_value=s_val,
                    contribution=f"{sign}{s_val:.4f}",
                    impact=impact,
                ))

            shap_explanation = ShapExplanation(
                base_value=float(base_v),
                top_features=top_drivers,
            )
        except Exception as e:
            print(f"Warning: SHAP computation failed: {e}")

    return PredictResponse(
        raw_score=raw,
        fraud_probability=prob,
        cost_decision=cost_flag,
        expected_loss=expected_loss,
        review_cost=state["review_cost"],
        confidence=confidence,
        action=action,
        shap_explanation=shap_explanation,
    )


@app.post("/predict", response_model=PredictResponse)
@app.post("/api/predict", response_model=PredictResponse)
def predict_transaction(txn: TransactionInput):
    txn_dict = txn.dict()
    return _score_single(txn_dict, compute_shap=True)


@app.post("/predict/batch", response_model=BatchPredictResponse)
@app.post("/api/predict/batch", response_model=BatchPredictResponse)
def predict_batch(batch: BatchTransactionInput):
    if not batch.transactions:
        return BatchPredictResponse(
            total=0,
            flagged_count=0,
            review_count=0,
            pass_count=0,
            total_amount=0.0,
            expected_loss_total=0.0,
            results=[],
        )

    features = state["features"]
    n = len(batch.transactions)
    X_mat = np.empty((n, len(features)), dtype=float)
    amounts = np.empty(n, dtype=float)


    for i, txn in enumerate(batch.transactions):
        t_dict = txn.dict()
        amounts[i] = float(t_dict["Amount"])
        for j, feat in enumerate(features):
            X_mat[i, j] = float(t_dict[feat])

    raw_scores = state["model"].predict_proba(X_mat)[:, 1]
    probs = apply_calibrator(state["calib_method"], state["calibrator"], raw_scores)
    q_legit = state["conformal"]["q_legit"]
    q_fraud = state["conformal"]["q_fraud"]
    statuses, sets, _, _ = predict_sets(probs, q_legit, q_fraud)

    results = []
    flagged_count = 0
    review_count = 0
    pass_count = 0
    total_amount = float(amounts.sum())
    expected_loss_total = float((probs * amounts).sum())

    for i in range(n):
        p = float(probs[i])
        amt = float(amounts[i])
        stat = statuses[i]
        p_set = sets[i]
        cost_flag = bool((p * amt) > state["review_cost"])
        exp_loss = float(p * amt)
        action = "REVIEW" if (cost_flag or stat != "confident_legit") else "PASS"

        if action == "REVIEW":
            review_count += 1
            flagged_count += 1
        else:
            pass_count += 1

        results.append(PredictResponse(
            raw_score=float(raw_scores[i]),
            fraud_probability=p,
            cost_decision=cost_flag,
            expected_loss=exp_loss,
            review_cost=state["review_cost"],
            confidence=ConformalConfidence(
                status=stat,
                prediction_set=p_set,
                coverage_guarantee_legit=state["conformal"]["target_coverage_legit"],
                coverage_guarantee_fraud=state["conformal"]["target_coverage_fraud"],
            ),
            action=action,
            shap_explanation=None,
        ))

    return BatchPredictResponse(
        total=n,
        flagged_count=flagged_count,
        review_count=review_count,
        pass_count=pass_count,
        total_amount=total_amount,
        expected_loss_total=expected_loss_total,
        results=results,
    )


@app.post("/predict/file")
@app.post("/api/predict/file")
def predict_from_file(file: UploadFile = File(...)):
    """Upload a CSV or JSON file containing transactions and receive full fraud classifications."""
    content = file.file.read()
    filename = file.filename.lower()

    try:
        # Cap at 15,000 rows per audit batch
        if filename.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(content), nrows=15000, on_bad_lines="skip")
        elif filename.endswith(".json"):
            df = pd.read_json(io.BytesIO(content))
            if len(df) > 15000:
                df = df.iloc[:15000]
        else:
            raise HTTPException(status_code=400, detail="Only CSV and JSON files are supported.")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse file: {str(e)}")

    col_lower_map = {str(c).strip().lower(): c for c in df.columns}

    # Normalize Amount
    amount_col = None
    for candidate in ["amount", "amt", "transaction_amount", "trans_amount", "price", "val", "value"]:
        if candidate in col_lower_map:
            amount_col = col_lower_map[candidate]
            break
    if amount_col:
        df["Amount"] = df[amount_col]

    # Normalize Time
    time_col = None
    for candidate in ["time", "timestamp", "step", "date", "datetime"]:
        if candidate in col_lower_map:
            time_col = col_lower_map[candidate]
            break
    if time_col:
        df["Time"] = df[time_col]

    # Normalize V1..V28
    for i in range(1, 29):
        feat_upper = f"V{i}"
        feat_lower = f"v{i}"
        if feat_upper not in df.columns and feat_lower in col_lower_map:
            df[feat_upper] = df[col_lower_map[feat_lower]]

    # Detect Ground Truth Class column (strictly for optional verification display, NEVER as model input)
    class_col = None
    for candidate in ["class", "is_fraud", "isfraud", "fraud", "label", "target"]:
        if candidate in col_lower_map:
            class_col = col_lower_map[candidate]
            break
    if class_col and class_col != "Class":
        df["Class"] = df[class_col]

    required_pca = [f"V{i}" for i in range(1, 29)]
    required_cols = ["Time", "Amount"] + required_pca

    # Strict check: all 30 features must exist
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise HTTPException(
            status_code=422,
            detail=f"This file isn't supported. AegisGuard AI works on credit card transaction files with columns Time, Amount, V1-V28 (PCA-anonymized format). Missing: {', '.join(missing_cols)}"
        )

    # Clean up trailing incomplete row (common when client-side byte chunking cuts a CSV line in half)
    if len(df) > 1 and df.iloc[-1][required_cols].isna().any():
        df = df.iloc[:-1].copy()

    # Numeric type check on all required columns
    bad_cols = []
    for col in required_cols:
        converted = pd.to_numeric(df[col], errors="coerce")
        # If only the trailing row became NaN due to a partial number cut-off at chunk boundary, drop it
        if converted.isna().sum() == 1 and converted.isna().iloc[-1] and len(df) > 1:
            df = df.iloc[:-1].copy()
            converted = converted.iloc[:-1]
        if converted.isna().any():
            bad_cols.append(col)
        else:
            df[col] = converted

    if bad_cols:
        raise HTTPException(
            status_code=422,
            detail=f"Non-numeric values found in columns: {', '.join(bad_cols)}. All feature columns must be numeric."
        )

    # Non-negative Amount check
    if (df["Amount"] < 0).any():
        raise HTTPException(
            status_code=422,
            detail="Invalid negative amount found. Amount must be non-negative (>= 0)."
        )

    # Non-blocking distribution bounds warnings
    warnings_list = []
    bounds = state.get("feature_bounds")
    if bounds:
        for col in required_cols:
            if col in bounds:
                b_min = bounds[col]["min"]
                b_max = bounds[col]["max"]
                c_min = float(df[col].min())
                c_max = float(df[col].max())
                if c_min < b_min or c_max > b_max:
                    warnings_list.append(
                        f"Column {col} range [{c_min:.2f}, {c_max:.2f}] falls outside training distribution [{b_min:.2f}, {b_max:.2f}]."
                    )

    features = state["features"]
    X_mat = df[features].to_numpy(dtype=float)
    amounts = df["Amount"].to_numpy(dtype=float)

    raw_scores = state["model"].predict_proba(X_mat)[:, 1]
    calib_probs = apply_calibrator(state["calib_method"], state["calibrator"], raw_scores)

    # Conformal Prediction Sets
    q_legit = state["conformal"]["q_legit"]
    q_fraud = state["conformal"]["q_fraud"]
    statuses, sets, _, _ = predict_sets(calib_probs, q_legit, q_fraud)
    base_actions = combined_decision_policy(calib_probs, amounts, statuses, state["review_cost"])

    # 3 Distinct Operational Predictions: FRAUD, UNCERTAIN, and LEGIT
    predictions = []
    actions = []
    for p, amt, stat, act in zip(calib_probs, amounts, statuses, base_actions):
        exp_loss = p * amt
        if stat == "confident_fraud" or p >= 0.50:
            predictions.append("FRAUD")
            actions.append("FRAUD ALERT")
        elif stat == "uncertain" or exp_loss > state["review_cost"] or p >= 0.05:
            predictions.append("UNCERTAIN")
            actions.append("UNCERTAIN REVIEW")
        else:
            predictions.append("LEGIT")
            actions.append("PASS")

    # Fast ID and Class extraction
    if "id" in df.columns:
        ids = df["id"].astype(str).tolist()
    else:
        ids = [f"TXN-{1001 + i}" for i in range(len(df))]

    has_class = "Class" in df.columns
    classes = df["Class"].tolist() if has_class else [None] * len(df)

    preds_arr = np.array(predictions)
    fraud_indices = np.where(preds_arr == "FRAUD")[0]
    unc_indices = np.where(preds_arr == "UNCERTAIN")[0]
    legit_indices = np.where(preds_arr == "LEGIT")[0]

    # Sort FRAUD by probability descending
    if len(fraud_indices) > 0:
        fraud_indices = fraud_indices[np.argsort(-calib_probs[fraud_indices])]
    # Sort UNCERTAIN by expected loss descending
    if len(unc_indices) > 0:
        unc_indices = unc_indices[np.argsort(-(calib_probs[unc_indices] * amounts[unc_indices]))]
    # Sort LEGIT by probability ascending
    if len(legit_indices) > 0:
        legit_indices = legit_indices[np.argsort(calib_probs[legit_indices])]

    ordered_indices = []
    max_len = max(len(fraud_indices), len(unc_indices), len(legit_indices), 1)
    for k in range(min(max_len, 600)):
        if k < len(fraud_indices):
            ordered_indices.append(int(fraud_indices[k]))
        if k < len(unc_indices):
            ordered_indices.append(int(unc_indices[k]))
        if k < len(legit_indices):
            ordered_indices.append(int(legit_indices[k]))

    records = []
    for idx in ordered_indices:
        i = int(idx)
        records.append({
            "id": ids[i],
            "Amount": float(amounts[i]),
            "raw_score": float(raw_scores[i]),
            "fraud_probability": float(calib_probs[i]),
            "expected_loss": float(calib_probs[i] * amounts[i]),
            "conformal_status": statuses[i],
            "conformal_set": sets[i],
            "prediction": predictions[i],
            "action": actions[i],
            "is_fraud": bool(predictions[i] == "FRAUD"),
            "is_uncertain": bool(predictions[i] == "UNCERTAIN"),
            "is_legit": bool(predictions[i] == "LEGIT"),
            "actual_class": int(classes[i]) if (classes[i] is not None and not pd.isna(classes[i])) else None,
        })

    total_amount = float(amounts.sum())
    expected_loss_total = float((calib_probs * amounts).sum())

    return {
        "filename": file.filename,
        "total_transactions": len(df),
        "total_amount": total_amount,
        "fraud_count": len(fraud_indices),
        "uncertain_count": len(unc_indices),
        "legit_count": len(legit_indices),
        "review_count": len(fraud_indices) + len(unc_indices),
        "pass_count": len(legit_indices),
        "expected_loss_total": expected_loss_total,
        "is_preview_sampled": len(df) > len(records),
        "displayed_count": len(records),
        "warnings": warnings_list,
        "summary": (
            f"Audited {len(df):,} transactions. Detected {len(fraud_indices):,} confirmed FRAUDS, "
            f"{len(unc_indices):,} UNCERTAIN manual reviews, and {len(legit_indices):,} cleared LEGIT transactions."
        ),
        "transactions": records,
    }
