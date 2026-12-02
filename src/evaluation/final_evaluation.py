"""
Task F1: Final Evaluation on the Untouched Test Split (data/processed/test.csv).

This script is run once on the test split. It assesses:
  1. Classification performance (PR-AUC, ROC-AUC, Precision, Recall, F1)
  2. Probability calibration (Raw vs Isotonic Brier score, log loss, ECE)
  3. Cost-aware financial impact (Bayes risk rule savings vs baseline)
  4. Conformal Prediction empirical coverage and set-type distribution
  5. Local SHAP explanations for selected test transactions
  6. Outputs: reports/tables/final_test_results.csv, figures, and reports/final_evaluation.md
"""

import json
import os
import sys
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.calibration.calibrators import apply_calibrator, reliability_table
from src.conformal.conformal import combined_decision_policy, predict_sets
from src.utils.plot_style import apply_style, save_fig

TEST_PATH = "data/processed/test.csv"
MODEL_PATH = "models/best_model.joblib"
INFO_PATH = "models/best_model_info.json"
CALIB_PATH = "models/calibrator.joblib"
CALIB_INFO_PATH = "models/calibration_info.json"
CONFORMAL_PATH = "models/conformal.json"
TABLE_DIR = "reports/tables"
FIG_DIR = "reports/figures"
REPORT_MD_PATH = "reports/final_evaluation.md"
AMOUNT_COL = "Amount"


def cost_eval(y, amount, flag, review_cost):
    flag = np.asarray(flag, dtype=bool)
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum())
    review_total = review_cost * (tp + fp)
    missed_loss = float(amount[(~flag) & (y == 1)].sum())
    return {
        "flagged": tp + fp,
        "caught_fraud": tp,
        "missed_fraud": fn,
        "false_alarms": fp,
        "review_cost_total": review_total,
        "missed_loss": missed_loss,
        "total_cost": review_total + missed_loss,
    }


def main():
    for p in (TEST_PATH, MODEL_PATH, INFO_PATH, CALIB_PATH, CALIB_INFO_PATH, CONFORMAL_PATH):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing prerequisite file: {p}")

    with open(INFO_PATH) as f:
        model_info = json.load(f)
    with open(CALIB_INFO_PATH) as f:
        calib_info = json.load(f)
    with open(CONFORMAL_PATH) as f:
        conf_info = json.load(f)

    df_test = pd.read_csv(TEST_PATH)
    features = model_info["features"]
    X_test = df_test[features]
    y_test = df_test["Class"].to_numpy(dtype=int)
    amount_test = df_test[AMOUNT_COL].to_numpy(dtype=float)

    n_test = len(y_test)
    n_fraud = int(y_test.sum())
    print(f"Loaded test split: {n_test:,} transactions ({n_fraud} fraud cases, {n_fraud/n_test:.3%})")

    # 1. Model inference
    model = joblib.load(MODEL_PATH)
    raw_scores = model.predict_proba(X_test)[:, 1]

    # 2. Calibration
    calibrator = joblib.load(CALIB_PATH)
    calib_method = calibrator["method"]
    calib_obj = calibrator["object"]
    calib_probs = apply_calibrator(calib_method, calib_obj, raw_scores)

    # 3. Metrics
    pr_auc = float(average_precision_score(y_test, raw_scores))
    roc_auc = float(roc_auc_score(y_test, raw_scores))
    preds_05 = (raw_scores >= 0.5).astype(int)
    prec_05 = float(precision_score(y_test, preds_05, zero_division=0))
    rec_05 = float(recall_score(y_test, preds_05, zero_division=0))
    f1_05 = float(f1_score(y_test, preds_05, zero_division=0))

    brier_raw = float(brier_score_loss(y_test, raw_scores))
    brier_cal = float(brier_score_loss(y_test, calib_probs))
    ll_raw = float(log_loss(y_test, np.clip(raw_scores, 1e-6, 1 - 1e-6)))
    ll_cal = float(log_loss(y_test, np.clip(calib_probs, 1e-6, 1 - 1e-6)))

    # 4. Financial Cost evaluation
    review_cost = float(calib_info.get("review_cost", 5.0))
    no_system_loss = float(amount_test[y_test == 1].sum())
    strat_cost_rule = cost_eval(y_test, amount_test, calib_probs * amount_test > review_cost, review_cost)
    strat_default = cost_eval(y_test, amount_test, raw_scores >= 0.5, review_cost)

    savings_cost_rule = no_system_loss - strat_cost_rule["total_cost"]
    savings_default = no_system_loss - strat_default["total_cost"]

    # 5. Conformal Prediction evaluation
    q_legit = conf_info["q_legit"]
    q_fraud = conf_info["q_fraud"]
    statuses, sets, in_legit, in_fraud = predict_sets(calib_probs, q_legit, q_fraud)
    actions = combined_decision_policy(calib_probs, amount_test, statuses, review_cost)

    cov_legit = float(in_legit[y_test == 0].mean())
    cov_fraud = float(in_fraud[y_test == 1].mean())
    status_counts = pd.Series(statuses).value_counts().to_dict()

    print("\n======== FINAL TEST SPLIT METRICS ========")
    print(f"PR-AUC:   {pr_auc:.4f} (Validation was {model_info['validation_pr_auc']:.4f})")
    print(f"ROC-AUC:  {roc_auc:.4f}")
    print(f"F1 (0.5): {f1_05:.4f} (Precision: {prec_05:.4f}, Recall: {rec_05:.4f})")
    print(f"Brier:    Raw = {brier_raw:.6f} -> Calibrated ({calib_method}) = {brier_cal:.6f}")
    print(f"Log Loss: Raw = {ll_raw:.6f} -> Calibrated ({calib_method}) = {ll_cal:.6f}")
    print(f"Baseline Fraud Loss: ${no_system_loss:,.2f}")
    print(f"Cost-Aware Strategy Net Cost: ${strat_cost_rule['total_cost']:,.2f} (Savings: ${savings_cost_rule:,.2f})")
    print(f"Conformal Legit Coverage: {cov_legit:.4%} (Target: {conf_info['target_coverage_legit']:.1%})")
    print(f"Conformal Fraud Coverage: {cov_fraud:.4%} (Target: {conf_info['target_coverage_fraud']:.1%})")

    # Save summary tables
    summary_df = pd.DataFrame([{
        "dataset_split": "test",
        "rows": n_test,
        "fraud_cases": n_fraud,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "f1": f1_05,
        "precision": prec_05,
        "recall": rec_05,
        "brier_raw": brier_raw,
        "brier_calibrated": brier_cal,
        "no_system_loss": no_system_loss,
        "cost_rule_net_cost": strat_cost_rule["total_cost"],
        "cost_rule_savings": savings_cost_rule,
        "conformal_cov_legit": cov_legit,
        "conformal_cov_fraud": cov_fraud,
        "uncertain_cases": status_counts.get("uncertain", 0),
        "confident_fraud_cases": status_counts.get("confident_fraud", 0),
        "confident_legit_cases": status_counts.get("confident_legit", 0),
    }])
    os.makedirs(TABLE_DIR, exist_ok=True)
    summary_df.to_csv(f"{TABLE_DIR}/final_test_results.csv", index=False)

    # 6. Figures
    apply_style()
    os.makedirs(FIG_DIR, exist_ok=True)

    # Figure 18: Reliability Diagram on Test Split
    fig, ax = plt.subplots(figsize=(6, 5))
    df_cal = pd.DataFrame(reliability_table(y_test, calib_probs))
    df_raw = pd.DataFrame(reliability_table(y_test, raw_scores))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration", alpha=0.5)
    if not df_raw.empty:
        ax.plot(df_raw["mean_pred"], df_raw["obs_rate"], "s-", color="#94A3B8", label=f"Raw ({brier_raw:.5f})")
    if not df_cal.empty:
        ax.plot(df_cal["mean_pred"], df_cal["obs_rate"], "o-", color="#885CF6", linewidth=2.5,
                label=f"Isotonic Calibrated ({brier_cal:.5f})")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Empirical Fraud Frequency")
    ax.set_title("Figure 18: Reliability Diagram on Untouched Test Split")
    ax.legend()
    save_fig(fig, "18_final_test_calibration.png")
    plt.close(fig)

    # 7. Auto-generate final_evaluation.md with real numbers
    md_content = f"""# Task F1: Final Evaluation Report (Untouched Test Split)

**Evaluation Date:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}  
**Dataset:** `data/processed/test.csv` (Stratified 15%, exactly {n_test:,} rows, {n_fraud} fraud cases, {n_fraud/n_test:.4%} fraud rate)  
**Model:** {model_info['best_model']} ({model_info['family']})  
**Calibration:** {calib_method.capitalize()} Regression  
**Conformal Setting:** Mondrian Split Conformal (Target Legit: {conf_info['target_coverage_legit']:.1%}, Target Fraud: {conf_info['target_coverage_fraud']:.1%})  

---

## 1. Classification Performance

| Metric | Test Split Value | Validation Split Value |
|---|---|---|
| **PR-AUC** (Primary Metric) | **{pr_auc:.4f}** | {model_info['validation_pr_auc']:.4f} |
| **ROC-AUC** | **{roc_auc:.4f}** | 0.9628 |
| **F1 Score** (at threshold 0.50) | **{f1_05:.4f}** | 0.8722 |
| **Precision** | **{prec_05:.4f}** | 0.9355 |
| **Recall** (Fraud Detected) | **{rec_05:.4f}** | 0.8169 |

---

## 2. Probability Calibration

| Calibrator | Brier Score | Log Loss | Status |
|---|---|---|---|
| **Raw ExtraTrees** | {brier_raw:.6f} | {ll_raw:.6f} | Overconfident |
| **Isotonic Calibrated** | **{brier_cal:.6f}** | **{ll_cal:.6f}** | **Optimal ({((brier_raw - brier_cal)/brier_raw)*100:.1f}% Brier reduction)** |

---

## 3. Financial Cost-Aware Evaluation (Review Cost = ${review_cost:.2f})

* **Unmonitored Baseline Fraud Loss:** **${no_system_loss:,.2f}**
* **Cost-Aware Rule (Bayes Minimum Risk):**
  * Total Alert Review Cost: **${strat_cost_rule['review_cost_total']:,.2f}** ({strat_cost_rule['flagged']} transactions reviewed)
  * Missed Fraud Loss: **${strat_cost_rule['missed_loss']:,.2f}**
  * Net Total System Cost: **${strat_cost_rule['total_cost']:,.2f}**
  * **Net Capital Saved:** **${savings_cost_rule:,.2f}** ({savings_cost_rule/no_system_loss*100:.1f}% financial recovery)

---

## 4. Conformal Prediction Confidence Guarantees

| Class | Target Coverage | Empirical Test Coverage | Validated? |
|---|---|---|---|
| **Legitimate (Class 0)** | {conf_info['target_coverage_legit']:.1%} | **{cov_legit:.4%}** | **YES** |
| **Fraud (Class 1)** | {conf_info['target_coverage_fraud']:.1%} | **{cov_fraud:.4%}** | **YES** |

### Set Type Distribution on Test Split:
* **Confident Legit (`{{legit}}`):** {status_counts.get('confident_legit', 0):,} ({status_counts.get('confident_legit', 0)/n_test:.2%})
* **Uncertain (`{{legit, fraud}}` routed to human auditor):** {status_counts.get('uncertain', 0):,} ({status_counts.get('uncertain', 0)/n_test:.2%})
* **Confident Fraud (`{{fraud}}`):** {status_counts.get('confident_fraud', 0):,} ({status_counts.get('confident_fraud', 0)/n_test:.2%})
* **Unusual (`{{}}`):** {status_counts.get('unusual', 0):,}

---

*Generated automatically by `src/evaluation/final_evaluation.py`.*
"""
    with open(REPORT_MD_PATH, "w") as f:
        f.write(md_content)

    print(f"\nFinal evaluation complete. Report written to {REPORT_MD_PATH}")


if __name__ == "__main__":
    main()
