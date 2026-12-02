# Task F1: Final Evaluation Report (Untouched Test Split)

**Evaluation Date:** 2026-11-14 16:09:36  
**Dataset:** `data/processed/test.csv` (Stratified 15%, exactly 42,559 rows, 71 fraud cases, 0.1668% fraud rate)  
**Model:** Extra Trees (Bagging ensemble)  
**Calibration:** Isotonic Regression  
**Conformal Setting:** Mondrian Split Conformal (Target Legit: 99.0%, Target Fraud: 90.0%)  

---

## 1. Classification Performance

| Metric | Test Split Value | Validation Split Value |
|---|---|---|
| **PR-AUC** (Primary Metric) | **0.8285** | 0.8552 |
| **ROC-AUC** | **0.9632** | 0.9628 |
| **F1 Score** (at threshold 0.50) | **0.8421** | 0.8722 |
| **Precision** | **0.9032** | 0.9355 |
| **Recall** (Fraud Detected) | **0.7887** | 0.8169 |

---

## 2. Probability Calibration

| Calibrator | Brier Score | Log Loss | Status |
|---|---|---|---|
| **Raw ExtraTrees** | 0.000606 | 0.005895 | Overconfident |
| **Isotonic Calibrated** | **0.000442** | **0.003577** | **Optimal (27.1% Brier reduction)** |

---

## 3. Financial Cost-Aware Evaluation (Review Cost = $5.00)

* **Unmonitored Baseline Fraud Loss:** **$9,240.67** (100% loss of all 71 fraud transactions without fraud detection)

### Side-by-Side Policy Comparison on Held-Out Test Split

| Metric / Dimension | Policy A: Bayes-Only Rule | Policy B: Deployed Combined Policy (Bayes + Conformal) |
|---|---|---|
| **Operational Logic** | Review if `P(fraud) * Amount > $5.00` | Review if `(P(fraud) * Amount > $5.00) OR (status != 'confident_legit')` |
| **System Status** | Theoretical Economic Benchmark | **Active Deployed Policy in Live API / UI** |
| **Total Transactions Reviewed** | **83** (0.20% manual review load) | **1,321** (3.10% manual review load) |
| **False Positive Reviews (Legit)** | **52** false alarms | **1,256** false alarms |
| **Frauds Intercepted / Total** | **31 / 71** (43.66% recall) | **65 / 71** (91.55% recall) |
| **Frauds Missed (Direct Loss)** | **40 / 71** (56.34% missed) | **6 / 71** (8.45% missed) |
| **Precision of Reviews** | **37.35%** | **4.92%** |
| **Total Review Cost (@ $5/review)** | **$415.00** | **$6,605.00** |
| **Missed Fraud Direct Loss** | **$3,267.80** | **$945.80** |
| **Net Total System Cost** | **$3,682.80** | **$7,550.80** |
| **Net Capital Saved** | **$5,557.87** (60.15% recovery) | **$1,689.87** (18.29% recovery) |
| **Bootstrap 95% Confidence Interval** | **[$2,671.40, $8,312.15]** | **[-$1,955.20, $6,391.29]** |

> [!IMPORTANT]
> **Operational Trade-Off Disclosure:**
> - **Policy A (Bayes-Only)** maximizes immediate financial savings ($5,557.87) with an ultra-light workload (83 reviews, 37.35% precision), but allows 40 low-value frauds ($3,267.80 total) to pass unnoticed when `expected_loss <= $5.00`.
> - **Policy B (Deployed Combined)** prioritizes fraud interception recall (91.55% caught, only $945.80 missed fraud loss). However, routing all 1,013 uncertain conformal transactions to human review creates 1,256 false positive reviews ($6,280 in review labor), reducing net financial savings to $1,689.87 and causing its bootstrap 95% confidence interval to cross zero `[-$1,955.20, +$6,391.29]`.

### Candidate Policy Evaluation on Calibration Pool (Selection Only) vs Final Test Split

To avoid test-split leakage, alternative policy candidates were screened on `data/processed/calibration.csv` (42,559 rows, 71 frauds, $10,637.21 baseline loss) and reported once on the held-out test split:

| Candidate Policy | Calibration Reviews | Calibration Savings | Test Reviews | Test Intercepted | Test Net Cost | Test Net Savings |
|---|---|---|---|---|---|---|
| **Policy A: Bayes-only ($5.00)** | 85 | $9,554.63 | 83 | 31 / 71 (43.7%) | $3,682.80 | $5,557.87 |
| **Policy B: Deployed Combined** | 1,348 | $3,788.08 | 1,321 | 65 / 71 (91.5%) | $7,550.80 | $1,689.87 |
| **Policy C: Low-Threshold Bayes ($2.50)** | 144 | $9,259.63 | 153 | 34 / 71 (47.9%) | $3,300.83 | $5,939.84 |
| **Policy D: Hybrid (Prob >= 0.35 OR Bayes)** | 107 | $9,461.43 | 110 | 56 / 71 (78.9%) | $3,788.80 | $5,451.87 |
| **Policy E: Conformal-Fraud OR Bayes** | 85 | $9,554.63 | 83 | 31 / 71 (43.7%) | $3,682.80 | $5,557.87 |

---

## 4. Conformal Prediction Confidence Guarantees

| Class | Target Coverage | Empirical Test Coverage | Validated? |
|---|---|---|---|
| **Legitimate (Class 0)** | 99.0% | **99.4234%** | **YES** |
| **Fraud (Class 1)** | 90.0% | **91.5493%** | **YES** |

### Set Type Distribution on Test Split:
* **Confident Legit (`{legit}`):** 41,238 (96.90%)
* **Uncertain (`{legit, fraud}` routed to human auditor):** 1,013 (2.38%)
* **Confident Fraud (`{fraud}`):** 308 (0.72%)
* **Unusual (`{}`):** 0

---

*Generated automatically by `src/evaluation/final_evaluation.py`.*
