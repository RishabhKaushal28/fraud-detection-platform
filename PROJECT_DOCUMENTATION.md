# Project Documentation

> **AegisGuard AI — Financial Fraud Detection & Risk Assessment Platform**  
> *B.Tech CSE Major Project (Phase II Implementation) · IILM University, School of Computer Science & Engineering*

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Complete Directory Structure](#2-complete-directory-structure)
3. [Comprehensive File-by-File Breakdown](#3-comprehensive-file-by-file-breakdown)
4. [Dependencies & Configuration](#4-dependencies--configuration)
5. [Component Interaction & Data Flow](#5-component-interaction--data-flow)

---

## 1. Project Overview

### Core Purpose

**AegisGuard AI** is a full-stack, production-grade financial fraud detection platform built on the **ULB Worldline Credit Card Fraud Detection dataset** (284,807 transactions, 0.17% fraud rate). Its defining characteristic is a **six-stage ML pipeline** that goes far beyond simple binary classification: it quantifies model confidence, translates predictions into monetary risk, provides local explanations per transaction, and delivers a cinematic interactive web dashboard for auditors.

The platform is designed as a B.Tech CSE Phase II major project demonstrating academic and production-level ML engineering simultaneously.

### Architecture Philosophy

The system is structured around six distinct, independently operable Python modules:

| Module | Responsibility |
|--------|---------------|
| **Module 1** (preprocessing, implied by data splits) | Stratified data splitting into train / calibration / test |
| **Module 2** (`train_compare.py`) | Train and rank 15 classifiers; select the champion |
| **Module 3** (`shap_explain.py`) | Global and local TreeExplainer SHAP explanations |
| **Module 4** (`calibrate.py`) | Isotonic probability calibration + Bayes cost-aware decision rule |
| **Module 5** (`run_conformal.py`) | Mondrian class-conditional conformal prediction sets |
| **Module 6** (`main.py`) | FastAPI REST backend serving all ML artefacts in real time |

The **React/Vite frontend** (`frontend/`) sits in front of the API as a single-page application, communicating exclusively through the `/api/*` proxy.

### Technology Stack

#### Backend (Python)
| Component | Technology |
|-----------|-----------|
| REST API Framework | FastAPI 0.x with Uvicorn ASGI |
| Input Validation | Pydantic v2 (field validators, `BaseModel`) |
| ML — Classifier | scikit-learn `ExtraTreesClassifier` (50-tree, SMOTE-balanced) |
| ML — Calibration | scikit-learn `IsotonicRegression` |
| ML — Conformal | Custom Mondrian Split Conformal (NumPy) |
| ML — Explainability | SHAP `TreeExplainer` |
| Data Processing | pandas, NumPy |
| Model Persistence | joblib |
| Statistical Tests | scipy (`spearmanr`, `ttest_rel`, `wilcoxon`) |
| Visualization | Matplotlib (headless `Agg` backend) |
| Gradient Boosting (zoo) | XGBoost, LightGBM (optional) |

#### Frontend (JavaScript)
| Component | Technology |
|-----------|-----------|
| Framework | React 18 (hooks, functional components) |
| Build Tool | Vite 5 |
| Styling | Tailwind CSS 3 (custom design system) |
| Animation | Framer Motion 11 |
| Charts | Recharts 2 |
| Design Language | Glassmorphism / Cinematic dark theme |

#### Artefact Formats
| Artefact | Format |
|----------|--------|
| Trained model | `.joblib` (compressed, level 3) |
| Calibrator bundle | `.joblib` dict `{method, object}` |
| Conformal quantiles | `.json` |
| Feature bounds | `.json` |
| Model metadata | `.json` |

### Key ML Results (Held-Out Test Split — 42,559 Transactions)

| Metric | Value |
|--------|-------|
| PR-AUC | **0.8285** (CI₉₅: [0.7303, 0.9022]) |
| ROC-AUC | 0.9632 |
| F1 Score | 0.8421 |
| Precision | 0.9032 |
| Recall | 0.7887 |
| Brier Score (Calibrated) | 0.000442 (27% improvement over raw) |
| Conformal Coverage — Legit | 99.42% (target: 99.0%) ✅ |
| Conformal Coverage — Fraud | 91.55% (target: 90.0%) ✅ |
| Net Savings (Deployed Policy) | **\$1,689.87** vs. unmonitored baseline |

---

## 2. Complete Directory Structure

```
fraud-detection-platform/
│
├── README.md                          # Project summary & API reference
├── FORENSIC_ARCHITECTURE_AUDIT.md    # Forensic audit report
├── requirements.txt                   # Python backend dependencies
├── sample_20_mixed.csv               # 20-row demo dataset (10 fraud, 10 legit)
│
├── data/
│   └── processed/
│       ├── calibration.csv           # Validation/calibration split
│       └── test.csv                  # Held-out untouched test split
│         (train.csv implied — large SMOTE-balanced training split)
│
├── models/
│   ├── best_model.joblib             # Serialised ExtraTreesClassifier
│   ├── best_model_info.json          # Model metadata (features, PR-AUC, etc.)
│   ├── calibrator.joblib             # Isotonic calibrator bundle
│   ├── calibration_info.json         # Calibration method & review cost
│   └── conformal.json                # Mondrian conformal quantiles (q_legit, q_fraud)
│
├── reports/
│   ├── figures/                      # Matplotlib PNG outputs (18+ figures)
│   │   └── *.png
│   ├── tables/                       # CSV analysis tables
│   │   ├── model_comparison.csv
│   │   ├── shap_feature_importance.csv
│   │   ├── calibration_comparison.csv
│   │   ├── cost_comparison.csv
│   │   ├── conformal_repeats.csv
│   │   └── final_test_results.csv
│   └── final_evaluation.md           # Auto-generated final evaluation report
│
├── src/
│   ├── api/
│   │   ├── main.py                   # FastAPI application (Module 6)
│   │   ├── schemas.py                # Pydantic request/response models
│   │   └── feature_bounds.json       # Training distribution bounds per feature
│   │
│   ├── calibration/
│   │   ├── calibrate.py              # Module 4: calibration script
│   │   ├── calibrators.py            # Calibration helpers (fit/apply/metrics)
│   │   └── calibration_plots.py      # Reliability & cost-curve plots
│   │
│   ├── conformal/
│   │   ├── conformal.py              # Conformal prediction core logic
│   │   ├── run_conformal.py          # Module 5: conformal execution script
│   │   └── conformal_plots.py        # Coverage & alpha-tradeoff plots
│   │
│   ├── evaluation/
│   │   └── final_evaluation.py       # Task F1: full test-split evaluation
│   │
│   ├── explain/
│   │   ├── shap_explain.py           # Module 3: SHAP computation & stability
│   │   └── shap_plots.py             # SHAP visualisation helpers
│   │
│   ├── models/
│   │   ├── model_zoo.py              # 15-model zoo definitions (ModelSpec)
│   │   ├── train_compare.py          # Module 2: training, ranking, champion saving
│   │   └── compare_plots.py          # Leaderboard & PR/ROC curve plots
│   │
│   └── utils/
│       └── plot_style.py             # Shared Matplotlib theme & save helper
│
├── frontend/
│   ├── index.html                    # Vite HTML entry point
│   ├── package.json                  # npm manifest
│   ├── vite.config.ts                # Vite + API proxy configuration
│   ├── tailwind.config.js            # Custom Tailwind design system
│   ├── postcss.config.js             # PostCSS (autoprefixer)
│   │
│   └── src/
│       ├── main.jsx                  # React DOM root bootstrap
│       ├── App.jsx                   # Root component → Dashboard
│       ├── index.css                 # Global Tailwind + glassmorphism CSS
│       │
│       ├── data/
│       │   └── realProjectData.js    # Static ML results, presets, chart data
│       │
│       └── components/
│           ├── Navbar.jsx            # Sticky glassmorphic navigation
│           ├── HeroBanner.jsx        # Hero section with live /api/metrics fetch
│           ├── Dashboard.jsx         # Bento-box layout orchestrator
│           ├── AnalyzeSection.jsx    # Single transaction scanner (live API)
│           ├── FileAuditScanner.jsx  # CSV/JSON batch file upload scanner
│           ├── BatchInspectionCard.jsx # Batch stream inspector with modal
│           ├── ShapCard.jsx          # Recharts SHAP bar chart
│           ├── CalibrationCard.jsx   # Recharts calibration line chart
│           ├── CostStrategyCard.jsx  # Recharts cost strategy bar chart
│           ├── ModelZooLeaderboard.jsx # Filterable model comparison table
│           └── Footer.jsx            # Project footer
│
├── test_verify/
│   ├── test_api_suite.py             # pytest: full endpoint + concurrency tests
│   ├── test_fault_injection.py       # pytest: break-it-on-purpose fault tests
│   ├── test_confusion_matrix_1000.py # pytest: 1000-row confusion matrix check
│   ├── test_regression_fixes.py      # pytest: regression fix validation
│   ├── test_unit_and_pipeline.py     # pytest: pipeline unit tests
│   ├── test_ui_selenium.py           # Selenium UI screenshot tests
│   ├── verify_correctness.py         # Standalone correctness verifier
│   ├── eval_policies.py              # Policy evaluation helper
│   ├── FINAL_REPORT.md / FIX_REPORT.md
│   ├── isolated_api.py               # Isolated test server
│   ├── port_forwarder.py             # Port forwarding utility
│   │
│   ├── data/
│   │   ├── sample_20_mixed.csv       # 20-row test dataset
│   │   ├── test_generic.csv          # Generic test CSV
│   │   └── processed/
│   │       ├── calibration.csv
│   │       └── test.csv
│   │
│   ├── models/                       # Copies of production models for testing
│   │   ├── best_model.joblib
│   │   ├── best_model_info.json
│   │   ├── calibration_info.json
│   │   ├── calibrator.joblib
│   │   └── conformal.json
│   │
│   ├── ui_before/ / ui_after/        # UI screenshot baselines and results
│   └── ui_*.png / ui_pixel_diff_results.json
│
└── .venv/                            # Python virtual environment (not committed)
```

---

## 3. Comprehensive File-by-File Breakdown

---

### 3.1 Root Level

---

#### `README.md`
**Purpose:** Project overview, ML pipeline description, all API endpoint documentation, and known limitations/security considerations.

**Key Sections:**
- Architecture & ML Pipeline (6-step numbered list)
- All REST endpoint signatures with methods and paths
- Known Limitations:
  1. No authentication (academic demo only)
  2. No rate limiting
  3. Strict feature-space constraints (Time, Amount, V1–V28)
  4. 10 MB body size cap

---

#### `requirements.txt`
**Purpose:** Declares the Python backend's direct package dependencies.

```text
pandas
numpy
scikit-learn
imbalanced-learn
matplotlib
joblib
xgboost
lightgbm
shap
```

> [!NOTE]
> `fastapi`, `uvicorn`, `httpx`, `pytest`, and `scipy` are installed in the `.venv` but not explicitly listed in `requirements.txt`, suggesting they were installed separately or are transitive dependencies. The `.venv` contains the full resolved set.

---

#### `sample_20_mixed.csv`
**Purpose:** A 20-row sample dataset containing exactly 10 confirmed frauds and 10 confirmed legitimate transactions drawn from `data/processed/test.csv`. Used as a demo upload file and embedded verbatim inside `FileAuditScanner.jsx` for instant one-click scanning. Contains all 31 columns: `Time`, `V1–V28`, `Amount`, `Class`.

---

### 3.2 `src/api/` — FastAPI Backend (Module 6)

---

#### `src/api/main.py`
**Purpose:** The primary FastAPI application — the brain of the entire runtime system. Loads all ML artefacts at startup and serves six distinct API endpoint groups.

**Application Setup:**
```python
app = FastAPI(
    title="AegisGuard AI Fraud Detection API",
    description="Explainable, Cost-Aware & Conformal Confidence Fraud Detection Platform",
    version="2.0.0",
)
```

**Global State Dictionary:**
```python
state = {
    "model":          None,   # ExtraTreesClassifier
    "features":       [],     # List of 30 feature names
    "calibrator":     None,   # IsotonicRegression object
    "calib_method":   "isotonic",
    "review_cost":    5.0,    # $ threshold for Bayes rule
    "conformal":      None,   # dict: {q_legit, q_fraud, ...}
    "explainer":      None,   # shap.TreeExplainer
    "samples":        [],     # 10 pre-loaded sample transactions
    "feature_bounds": {},     # Training distribution bounds
}
```

**Middleware Stack (applied in order):**
1. `ContentSizeLimitMiddleware` — rejects requests > 10 MB with HTTP 413
2. `CORSMiddleware` — allows `localhost:5173` and `localhost:3000` by default; overridden by `ALLOWED_ORIGINS` env var

**Startup Event (`load_artifacts`):**
Loads in sequence:
1. `models/best_model_info.json` → feature list (30 features)
2. `models/best_model.joblib` → trained `ExtraTreesClassifier`
3. `models/calibrator.joblib` → `{method, object}` bundle
4. `models/calibration_info.json` → review cost (\$5.00)
5. `models/conformal.json` → `{q_legit, q_fraud, ...}`
6. Builds `shap.TreeExplainer(model)` once — expensive, amortised
7. Loads 5 fraud + 5 legit samples from `data/processed/calibration.csv`
8. Loads `feature_bounds.json` for OOD detection warnings

**Key Internal Function:**

```python
def _score_single(txn_dict: dict, compute_shap: bool = True) -> PredictResponse:
    """
    Full inference pipeline for one transaction.

    Args:
        txn_dict: dict mapping feature names to float values
        compute_shap: whether to compute SHAP top-5 feature attributions

    Steps:
        1. Extract 30 feature values in canonical order → (1×30) matrix
        2. raw = model.predict_proba(X_mat)[0, 1]
        3. prob = apply_calibrator("isotonic", calibrator, [raw])
        4. statuses, sets = predict_sets([prob], q_legit, q_fraud)
        5. cost_flag = (prob * amount) > review_cost
        6. action = "REVIEW" if (cost_flag or status != "confident_legit") else "PASS"
        7. SHAP: explainer.shap_values(X_mat) → top-5 by |SHAP| for fraud class

    Returns:
        PredictResponse with all fields populated
    """
```

**SHAP Computation:**
- Calls `state["explainer"].shap_values(X_mat)` on a 1×30 matrix
- Extracts fraud-class SHAP values via `fraud_class_values()`
- Sorts top 5 by absolute magnitude
- Labels each as `"Risk Indicator"` (SHAP > 0.05), `"Safety Signal"` (< -0.05), or `"Neutral"`

**Endpoint Summary:**

| Method | Path | Alias | Description |
|--------|------|-------|-------------|
| GET | `/` | `/api` | Service discovery |
| GET | `/health` | `/api/health` | Model status and config |
| GET | `/metrics` | `/api/metrics` | Hardcoded verified test-split metrics |
| GET | `/model-info` | `/api/model-info` | Full model/calibration/conformal JSON |
| GET | `/samples` | `/api/samples` | 10 pre-loaded sample transactions |
| POST | `/predict` | `/api/predict` | Single transaction + SHAP |
| POST | `/predict/batch` | `/api/predict/batch` | Vectorised batch (up to 15,000) |
| POST | `/predict/file` | `/api/predict/file` | CSV/JSON file upload & audit |

**`/predict/file` File Processing Logic:**
1. Reads CSV (`nrows=15000`, `on_bad_lines="skip"`) or JSON (truncated to 15,000)
2. Column normalisation: maps `amount/amt/transaction_amount` → `Amount`; `time/timestamp/step` → `Time`; `v1..v28` → `V1..V28`
3. Detects optional `Class`/`is_fraud`/`label` column for ground-truth display only
4. Rejects with HTTP 422 if any of the 30 required features is missing
5. Drops trailing incomplete row (CSV chunking artefact)
6. Validates all features are numeric; rejects non-numeric with 422
7. Rejects negative `Amount` with 422
8. Emits non-blocking OOD warnings if any feature exceeds training distribution bounds
9. Runs vectorised inference: `predict_proba → calibrate → conformal → Bayes`
10. Classifies each transaction into `FRAUD` / `UNCERTAIN` / `LEGIT`
11. Returns up to 600 results sorted by priority (Frauds by prob desc, Uncertain by expected loss desc, Legit by prob asc), interleaved round-robin

**Complete Source Code:** [`src/api/main.py`](file:///c:/Users/Rishabh/fraud-detection-platform/src/api/main.py)

---

#### `src/api/schemas.py`
**Purpose:** All Pydantic v2 request and response models. Defines the strict contract between the API and its clients.

```python
class TransactionInput(BaseModel):
    """
    30-feature credit card transaction.
    Fields: Time, Amount (ge=0.0), V1..V28 (all required floats)

    @field_validator("*", mode="before")
    Rejects NaN and Inf values before Pydantic coercion.
    """
    Time: float
    Amount: float = Field(..., ge=0.0)
    V1: float
    # ... V2 through V28

class BatchTransactionInput(BaseModel):
    transactions: List[TransactionInput]  # max_length=15000

class ConformalConfidence(BaseModel):
    status: str                          # "confident_legit" | "confident_fraud" | "uncertain" | "unusual"
    prediction_set: List[str]            # e.g. ["legit"] or ["legit", "fraud"]
    coverage_guarantee_legit: float      # 0.99
    coverage_guarantee_fraud: float      # 0.90

class ShapFeatureContribution(BaseModel):
    feature: str           # e.g. "V14"
    value: float           # actual feature value in this transaction
    shap_value: float      # SHAP value for fraud class
    contribution: str      # formatted "+0.3840" or "-0.1420"
    impact: str            # "Risk Indicator" | "Safety Signal" | "Neutral"

class ShapExplanation(BaseModel):
    base_value: float                        # model's average fraud probability
    top_features: List[ShapFeatureContribution]  # top 5 by |SHAP|

class PredictResponse(BaseModel):
    raw_score: float
    fraud_probability: float
    cost_decision: bool
    expected_loss: float
    review_cost: float
    confidence: ConformalConfidence
    action: str                              # "REVIEW" | "PASS"
    shap_explanation: Optional[ShapExplanation]

class BatchPredictResponse(BaseModel):
    total: int
    flagged_count: int
    review_count: int
    pass_count: int
    total_amount: float
    expected_loss_total: float
    results: List[PredictResponse]
```

**Complete Source Code:** [`src/api/schemas.py`](file:///c:/Users/Rishabh/fraud-detection-platform/src/api/schemas.py)

---

#### `src/api/feature_bounds.json`
**Purpose:** A JSON dictionary mapping each of the 30 feature names to `{min, max}` values computed from the training distribution. Used by the `/predict/file` endpoint to generate non-blocking out-of-distribution warnings when uploaded file features fall outside training ranges.

---

### 3.3 `src/calibration/` — Probability Calibration (Module 4)

---

#### `src/calibration/calibrators.py`
**Purpose:** Pure-function calibration helpers used by both Module 4 (offline) and Module 6 (online/runtime).

```python
METHODS = ("none", "platt", "isotonic")
# Fraud-aware bin edges (zoomed in on the low-probability region)
BIN_EDGES = np.array([0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0001])

def _logit(p) -> np.ndarray:
    """Clip to [EPS, 1-EPS], compute log(p/(1-p)), reshape to (n,1)."""

def fit_calibrator(method: str, raw: np.ndarray, y: np.ndarray) -> object | None:
    """
    Learn calibration mapping.
    - 'none':     returns None (passthrough)
    - 'platt':    LogisticRegression(C=1e6) on logit-transformed scores
    - 'isotonic': IsotonicRegression(out_of_bounds='clip') on raw scores
    """

def apply_calibrator(method: str, obj: object, raw: np.ndarray) -> np.ndarray:
    """
    Convert raw scores to calibrated probabilities.
    - 'none':     passthrough
    - 'platt':    obj.predict_proba(logit(raw))[:, 1]
    - 'isotonic': obj.predict(raw)
    Returns: np.ndarray of probabilities in [0, 1]
    """

def reliability_table(y: np.ndarray, p: np.ndarray) -> list[dict]:
    """For each probability bin: {count, mean_pred, obs_rate}."""

def calibration_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    """
    Returns: {brier, log_loss, ece, mean_predicted, actual_fraud_rate}
    ECE = Σ (bin_weight × |mean_pred - obs_rate|)
    """
```

**Complete Source Code:** [`src/calibration/calibrators.py`](file:///c:/Users/Rishabh/fraud-detection-platform/src/calibration/calibrators.py)

---

#### `src/calibration/calibrate.py`
**Purpose:** Module 4 execution script. Runs the full calibration pipeline and produces saved artefacts.

**Pipeline Steps:**
1. 5-Fold Out-of-Fold Calibration Scoring — honest Brier/LogLoss evaluation per method
2. Best Method Selection — minimise Brier score → `isotonic` wins
3. Final Fit — fit chosen calibrator on all calibration rows for production use
4. Cost Strategy Comparison across 5 decision rules
5. Sensitivity Analysis — sweeps review cost from \$1 to \$50
6. **Saves:** `models/calibrator.joblib`, `models/calibration_info.json`

```python
def cost_breakdown(y, amount, flag, review_cost) -> dict:
    """
    Returns: flagged, caught_fraud, missed_fraud, false_alarms,
             review_cost_total, missed_loss, total_cost
    """

def best_fixed_threshold(y, amount, prob, review_cost, grid) -> tuple:
    """
    Exhaustive threshold grid search minimising total cost.
    Returns: (best_threshold, best_cost, all_costs_array)
    """
```

**Complete Source Code:** [`src/calibration/calibrate.py`](file:///c:/Users/Rishabh/fraud-detection-platform/src/calibration/calibrate.py)

---

#### `src/calibration/calibration_plots.py`
**Purpose:** Produces 4 Matplotlib figures — reliability curves, cost-curve sweep, strategy cost bar chart, sensitivity analysis.

---

### 3.4 `src/conformal/` — Conformal Prediction (Module 5)

---

#### `src/conformal/conformal.py`
**Purpose:** Core conformal prediction mathematics. Framework-agnostic; works on any calibrated probabilities.

```python
def compute_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """
    Finite-sample-corrected conformal quantile.
    Formula: q_k = sorted_scores[ ceil((n+1)(1-alpha)) - 1 ]

    Args:
        scores: nonconformity scores for one class
                (p for legit, 1-p for fraud)
        alpha:  error rate (0.01 → 99% coverage)
    Returns: float quantile threshold
    """

def predict_sets(probabilities: np.ndarray, q_legit: float, q_fraud: float):
    """
    Mondrian class-conditional prediction sets.

    Nonconformity scores:
        s_legit(x) = p(x)         → included if <= q_legit
        s_fraud(x) = 1 - p(x)    → included if <= q_fraud

    Status labels:
        "confident_legit": legit in set, fraud not
        "confident_fraud": fraud in set, legit not
        "uncertain":       both in set (ambiguous)
        "unusual":         neither in set (extreme outlier)

    Returns: (statuses, prediction_sets, in_legit_mask, in_fraud_mask)
    """

def combined_decision_policy(
    prob: np.ndarray,
    amount: np.ndarray,
    statuses: list,
    review_cost: float = 5.0
) -> list:
    """
    action = "REVIEW" if (prob * amount > review_cost)
                      OR (status != "confident_legit")
    else "PASS"
    """
```

**Complete Source Code:** [`src/conformal/conformal.py`](file:///c:/Users/Rishabh/fraud-detection-platform/src/conformal/conformal.py)

---

#### `src/conformal/run_conformal.py`
**Purpose:** Module 5 execution script. Fits and validates conformal quantiles; produces all conformal artefacts.

**Pipeline Steps:**
1. Out-of-fold calibrated probabilities (5-fold stratified)
2. Compute class-conditional quantiles `q_legit` (α=0.01) and `q_fraud` (α=0.10)
3. Evaluate prediction sets on the full calibration split
4. Repeated random 50/50 splits (200 repeats) — empirical coverage validation
5. Alpha tradeoff sweep — 8 alpha values
6. **Saves:** `models/conformal.json`, 3 CSV tables, 3 figures

**Saved `conformal.json`:**
```json
{
  "method": "Class-conditional Mondrian Split Conformal",
  "alpha_fraud": 0.1,
  "alpha_legit": 0.01,
  "q_fraud": 0.9991809991809992,
  "q_legit": 0.002554278416347382,
  "target_coverage_fraud": 0.9,
  "target_coverage_legit": 0.99,
  "empirical_coverage_fraud": 0.9154929577464789,
  "empirical_coverage_legit": 0.9939747693466391,
  "review_cost": 5.0,
  "policy": "action = REVIEW if (prob * amount > review_cost) or (status != 'confident_legit') else PASS"
}
```

**Complete Source Code:** [`src/conformal/run_conformal.py`](file:///c:/Users/Rishabh/fraud-detection-platform/src/conformal/run_conformal.py)

---

#### `src/conformal/conformal_plots.py`
**Purpose:** Produces Figure 15 (coverage by class), Figure 16 (set distribution), Figure 17 (alpha tradeoff).

---

### 3.5 `src/explain/` — SHAP Explainability (Module 3)

---

#### `src/explain/shap_explain.py`
**Purpose:** Module 3 execution script + utility functions shared with the FastAPI runtime.

**Key Utility Functions (imported by `main.py`):**

```python
def fraud_class_values(sv) -> np.ndarray:
    """
    Normalises SHAP output across versions:
    - If sv is a list: return sv[1] (fraud class)
    - If sv is 3D (n_samples, n_features, n_classes): return sv[:, :, 1]
    Returns: (n_samples, n_features) array for fraud class
    """

def fraud_base_value(expected_value) -> float:
    """
    Extracts scalar base value for the fraud class:
    - If array of length 2: return ev[1]
    - Else: return ev[0]
    """

def compute_shap(explainer, X, chunk=50) -> np.ndarray:
    """
    Chunked SHAP computation with progress display.
    Returns: (n_samples, n_features) SHAP value matrix for fraud class
    """

def stability_check(shap_global, features, seed=42) -> dict:
    """
    Splits SHAP matrix into two random halves.
    Spearman rank correlation of mean |SHAP| importance between halves.
    Returns: {spearman_rank_correlation, top10_overlap, rows_per_half}
    Result on this dataset: r = 0.998 (extremely stable)
    """
```

**Main Execution Flow:**
1. Load model and calibration split
2. Score all transactions; identify fraud/legit indices
3. Build explain set: all frauds + random legits (up to `--n-samples`, default 300)
4. Run `TreeExplainer.shap_values()` in 50-row chunks
5. Sanity check: `max|base + sum(SHAP) - model_score|` ≈ 0
6. Compute global importance table (mean |SHAP| per feature)
7. Run stability check
8. Generate local explanation waterfall plots for 4 selected cases

**Complete Source Code:** [`src/explain/shap_explain.py`](file:///c:/Users/Rishabh/fraud-detection-platform/src/explain/shap_explain.py)

---

#### `src/explain/shap_plots.py`
**Purpose:** Produces 4 SHAP visualisation types — global importance bar, beeswarm, local waterfall, dependence plots.

---

### 3.6 `src/models/` — Model Training & Selection (Module 2)

---

#### `src/models/model_zoo.py`
**Purpose:** Declarative catalogue of all 15+ classifiers compared in Module 2.

```python
@dataclass
class ModelSpec:
    name: str
    family: str               # for plot colouring
    estimator: Any            # sklearn-compatible estimator
    max_train_rows: Optional[int] = None  # row cap for slow models

def scaled(model):
    """Wraps any model in StandardScaler pipeline."""
    return make_pipeline(StandardScaler(), model)

def get_model_zoo(seed: int = 42) -> list[ModelSpec]:
    """
    Returns 14–17 ModelSpec objects (optional XGBoost, LightGBM, CatBoost).

    Model families:
    - Linear: LogisticRegression, RidgeClassifier, Linear SVM (SGD), LDA
    - Probabilistic: GaussianNB
    - Instance-based: KNeighborsClassifier (capped at 50k rows)
    - Single tree: DecisionTreeClassifier
    - Bagging ensemble: RandomForest, ExtraTrees (100 trees), Bagging
    - Boosting: AdaBoost, GradientBoosting (capped 100k), HistGradientBoosting
    - Neural network: MLPClassifier (64→32 hidden layers, early stopping)
    - Optional: XGBoost, LightGBM, CatBoost
    """
```

**Complete Source Code:** [`src/models/model_zoo.py`](file:///c:/Users/Rishabh/fraud-detection-platform/src/models/model_zoo.py)

---

#### `src/models/train_compare.py`
**Purpose:** Module 2 script that trains all zoo models and selects the champion.

```python
def load_split(path: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Loads a CSV split, separates X (features) from y (Class column)."""

def get_scores(model, X) -> np.ndarray:
    """Returns predict_proba[:, 1] if available, else decision_function."""

def bootstrap_ci(y, scores, n_boot: int, seed=42) -> tuple[float, float]:
    """200-resample bootstrap 95% CI on PR-AUC."""

def compute_metrics(y, scores, y_pred) -> dict:
    """
    Returns: pr_auc, roc_auc, precision, recall, f1, best_f1, mcc, balanced_acc
    """
```

**Selection Criterion:** Highest **PR-AUC** on the calibration split.  
**Winner:** Extra Trees (PR-AUC = 0.8552, training time = 5.51s)

**Saves:**
- `models/best_model.joblib`
- `models/best_model_info.json`

**Complete Source Code:** [`src/models/train_compare.py`](file:///c:/Users/Rishabh/fraud-detection-platform/src/models/train_compare.py)

---

#### `src/models/compare_plots.py`
**Purpose:** Produces 6 Matplotlib comparison plots — leaderboard bar chart, metrics heatmap, PR curves, ROC curves, confusion matrices (top-4), speed vs. accuracy scatter.

---

### 3.7 `src/evaluation/final_evaluation.py`

**Purpose:** One-time final evaluation run on the untouched `data/processed/test.csv`. Produces all official numbers reported in the project.

**What It Computes:**
1. Classification metrics at threshold 0.5 (PR-AUC, ROC-AUC, F1, Precision, Recall)
2. Calibration: Brier score and log loss for raw vs. calibrated
3. Financial cost: Bayes rule savings vs. no-system baseline
4. Conformal: empirical coverage vs. target for both classes
5. Figure 18: Reliability diagram on test split
6. Auto-generates `reports/final_evaluation.md`

```python
def cost_eval(y, amount, flag, review_cost) -> dict:
    """
    Returns: flagged, caught_fraud, missed_fraud, false_alarms,
             review_cost_total, missed_loss, total_cost
    """
```

**Complete Source Code:** [`src/evaluation/final_evaluation.py`](file:///c:/Users/Rishabh/fraud-detection-platform/src/evaluation/final_evaluation.py)

---

### 3.8 `src/utils/plot_style.py`

**Purpose:** Shared Matplotlib configuration for consistent, publication-quality figures across all modules.

```python
FAMILY_COLORS = {
    "Linear": "#4C72B0",
    "Bagging ensemble": "#55A868",
    "Boosting": "#C44E52",
    "Neural network": "#DD8452",
    # ... etc.
}

def apply_style() -> None:
    """Sets rcParams: 110 DPI preview, 300 DPI save, DejaVu Sans, clean spines."""

def family_legend_handles(families) -> list:
    """Returns coloured square Line2D legend handles for given model families."""

def save_fig(fig, filename: str, out_dir="reports/figures") -> str:
    """Saves figure as 300 DPI PNG and closes it."""
```

**Complete Source Code:** [`src/utils/plot_style.py`](file:///c:/Users/Rishabh/fraud-detection-platform/src/utils/plot_style.py)

---

### 3.9 `models/` — Serialised ML Artefacts

---

#### `models/best_model.joblib`
Joblib-compressed (level 3) `ExtraTreesClassifier` trained on `data/processed/train.csv` (396,554 SMOTE-balanced rows, 50 trees, `min_samples_leaf=2`, `n_jobs=-1`).

---

#### `models/best_model_info.json`
```json
{
  "best_model": "Extra Trees",
  "family": "Bagging ensemble",
  "validation_pr_auc": 0.855245780828191,
  "features": ["Time", "V1", "V2", ..., "V28", "Amount"],
  "train_rows_used": 396554,
  "selected_on": "data/processed/calibration.csv",
  "created": "2026-10-29T14:21:20"
}
```
The 30-element `features` list is the **canonical feature order** for all inference.

---

#### `models/calibrator.joblib`
Bundle: `{"method": "isotonic", "object": <IsotonicRegression instance>}`. Loaded by API at startup.

---

#### `models/calibration_info.json`
```json
{
  "calibration_method": "isotonic",
  "review_cost": 5.0,
  "decision_rule": "flag when calibrated_probability * amount > review_cost",
  "brier_by_method": {"none": ..., "platt": ..., "isotonic": ...}
}
```

---

#### `models/conformal.json`
```json
{
  "q_fraud": 0.9991809991809992,
  "q_legit": 0.002554278416347382,
  "target_coverage_fraud": 0.9,
  "target_coverage_legit": 0.99,
  "empirical_coverage_fraud": 0.9155,
  "empirical_coverage_legit": 0.9940
}
```
`q_legit = 0.00255` means only P(fraud) ≤ 0.00255 is classified as `confident_legit`. `q_fraud = 0.9992` means only P(fraud) > 0.0008 includes "fraud" in the set.

---

### 3.10 Frontend — React/Vite SPA

---

#### `frontend/vite.config.ts`
**Purpose:** Vite development server configuration with API proxy.

```typescript
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    host: true,
    proxy: {
      '/api':     { target: 'http://localhost:8000', changeOrigin: true },
      '/figures': { target: 'http://localhost:8000', changeOrigin: true },
    },
  },
});
```

> [!IMPORTANT]
> All fetch calls use the `/api/` prefix. The Vite dev server transparently proxies them to FastAPI. In production, a reverse proxy (nginx/Caddy) must handle this routing.

---

#### `frontend/tailwind.config.js`
**Purpose:** Custom Tailwind CSS design system extending the default theme.

**Custom Colour Palette (60-30-10 rule):**
- **60% — Forest Green** (`forest-950` to `forest-600`): deep backgrounds, containers
- **30% — Sand Beige** (`sand-50` to `sand-muted`): text, borders, secondary elements
- **10% — Electric Purple** (`purple-neon: #885CF6`, `purple-bright: #A78BFA`): accent, CTAs, charts

**Custom Utilities:** `shadow-glow-purple`, `animate-pulse-slow`, `animate-float`

---

#### `frontend/src/index.css`
**Purpose:** Global CSS supplementing Tailwind with custom component classes.

```css
/* Core glassmorphism classes */
.glass-panel {
  background: rgba(232, 220, 196, 0.04);
  backdrop-filter: blur(20px);
  border: 1px solid rgba(232, 220, 196, 0.12);
}
.glass-button {
  background: linear-gradient(135deg, rgba(136, 92, 246, 0.95), rgba(109, 40, 217, 0.9));
}
.ambient-glow { /* Cinematic radial glow backdrop */ }
```

---

#### `frontend/src/main.jsx`
**Purpose:** React DOM bootstrap. Mounts `<App />` into `#root` with `React.StrictMode`.

---

#### `frontend/src/App.jsx`
**Purpose:** Root component. Renders `<Dashboard />` full-width, full-height.

---

#### `frontend/src/components/Dashboard.jsx`
**Purpose:** Top-level layout orchestrator. Manages `activeTab` state (5 tabs) and conditionally renders all bento-box sections using Framer Motion stagger animations.

**State:** `activeTab: 'dashboard' | 'analyze' | 'files' | 'shap' | 'calibration' | 'batch'`

**Conditional Rendering:**
```jsx
// AnalyzeSection → 'dashboard' or 'analyze'
// FileAuditScanner → 'dashboard' or 'files'
// ShapCard + CalibrationCard → 'dashboard' or 'shap' or 'calibration'
// CostStrategyCard + ModelZooLeaderboard → 'dashboard' or 'calibration'
// BatchInspectionCard → 'dashboard' or 'batch'
```

**Cinematic Ambient Glows:** Two fixed `div` elements with large blur radii create the persistent ambient lighting effect.

**Complete Source Code:** [`frontend/src/components/Dashboard.jsx`](file:///c:/Users/Rishabh/fraud-detection-platform/frontend/src/components/Dashboard.jsx)

---

#### `frontend/src/components/Navbar.jsx`
**Purpose:** Sticky glassmorphic navigation bar.

**Props:** `activeTab: string`, `setActiveTab: (tab: string) => void`

**Navigation Items:** Bento Dashboard | Single Txn Scanner | File Audit Scanner | SHAP Explainability | Cost & Calibration

**Complete Source Code:** [`frontend/src/components/Navbar.jsx`](file:///c:/Users/Rishabh/fraud-detection-platform/frontend/src/components/Navbar.jsx)

---

#### `frontend/src/components/HeroBanner.jsx`
**Purpose:** Hero section displaying project title, description, and 4 live stat pills.

**Live Fetch on Mount:**
```js
fetch('/api/metrics')
  .then(res => res.json())
  .then(data => setMeta(prev => ({
    ...prev,
    prAuc: data.pr_auc,
    rocAuc: data.roc_auc,
    // etc.
  })));
```
Falls back to static values from `realProjectData.js` if the API is offline.

**Complete Source Code:** [`frontend/src/components/HeroBanner.jsx`](file:///c:/Users/Rishabh/fraud-detection-platform/frontend/src/components/HeroBanner.jsx)

---

#### `frontend/src/components/AnalyzeSection.jsx`
**Purpose:** Single transaction real-time scanner — the primary interactive feature.

**State:**
```js
selectedPreset    // currently selected preset transaction
jsonText          // textarea content (editable JSON)
isLoading         // spinner state
analysisResult    // last prediction result
parseError        // JSON/API error message
```

**Key Async Function:**
```js
async handleAnalyze(e):
  1. Parse jsonText as JSON
  2. POST /api/predict with parsed data
  3. If response OK: map API fields to analysisResult
  4. If HTTP error: extract detail from Pydantic validation errors
  5. If network error: show backend unreachable message
```

**Risk Categorisation (client-side, mirrors backend logic):**
```js
if (confStatus === 'confident_fraud' || prob >= 0.50) → 'FRAUD'
else if (confStatus === 'uncertain' || prob >= 0.05 || expLoss > 5.0) → 'UNCERTAIN'
else → 'LEGIT'
```

**Visual Components:**
- 4 preset transaction buttons
- Monaco-style textarea JSON editor with macOS traffic light dots
- SVG circular probability gauge (animated stroke offset: `strokeDashoffset = C × (1 - prob)`)
- Verdict badge (colour-coded: red/purple/emerald with glow shadows)
- Conformal confidence panel (status + prediction set)
- Bayes cost breakdown panel (expected loss vs. review cost)
- Local SHAP top-5 drivers list

**Preset Transactions:**
1. High-Value Stolen Card Attack (\$1,845.50) — confident fraud
2. Daily Coffee Shop (\$12.80) — confident legit
3. Borderline E-Commerce (\$320.00) — uncertain, human review
4. Micro-Charge (\$3.50) — Bayes cost-aware PASS despite P(fraud) = 52%

**Complete Source Code:** [`frontend/src/components/AnalyzeSection.jsx`](file:///c:/Users/Rishabh/fraud-detection-platform/frontend/src/components/AnalyzeSection.jsx)

---

#### `frontend/src/components/FileAuditScanner.jsx`
**Purpose:** Full file upload audit system with executive summary and paginated results table.

**State:** `fileData`, `isProcessing`, `errorMessage`, `selectedFilter`, `searchQuery`, `currentPage`, `pageSize`

**Embedded Sample Data:** 25-row real CSV from `test.csv` embedded as a template literal string for instant-scan and CSV download.

**File Upload Flow:**
```js
handleFileUpload(e):
  1. Chunk file to 6 MB if > 6 MB (memory safety)
  2. POST /api/predict/file as multipart FormData
  3. If OK: setFileData(data) → renders results
  4. If error: extract and show detail string
```

**Client-Side Filtering (`useMemo`):**
Combines `selectedFilter` and `searchQuery` across `id`, `Amount`, `action`, `conformal_status`, and `fraud_probability` fields.

**Pagination:** 25 / 50 / 100 / 250 / All (max 500 visible), with Prev/Next controls.

**Results Table:** TXN ID | Amount | P(Fraud) | Expected Loss | Conformal Status | Ground Truth | Verdict

**Complete Source Code:** [`frontend/src/components/FileAuditScanner.jsx`](file:///c:/Users/Rishabh/fraud-detection-platform/frontend/src/components/FileAuditScanner.jsx)

---

#### `frontend/src/components/BatchInspectionCard.jsx`
**Purpose:** Batch stream inspector with pre-loaded 20-transaction balanced sample and clickable row deep audit modal.

**Pre-loaded Sample:** 7 FRAUD + 4 UNCERTAIN + 9 LEGIT hardcoded transactions covering all three output categories.

**Features:**
- File upload via `/api/predict/file` with 5 MB chunk guard
- 3-way filter + search + pagination (10/15/25/50 rows per page)
- Live status banner with animated green pulse indicator
- **Deep Audit Modal** — full-screen overlay per transaction showing:
  - Transaction value, calibrated probability, Bayes expected loss
  - System classification, routing policy (BLOCK / ROUTE TO HUMAN / AUTO-CLEAR)

**Complete Source Code:** [`frontend/src/components/BatchInspectionCard.jsx`](file:///c:/Users/Rishabh/fraud-detection-platform/frontend/src/components/BatchInspectionCard.jsx)

---

#### `frontend/src/components/ShapCard.jsx`
**Purpose:** Global SHAP feature importance visualisation as a Recharts horizontal bar chart.

**Chart:** `BarChart layout="vertical"` with electric purple gradient + SVG `feGaussianBlur` glow filter. Toggle Top 10 / Top 5 Drivers. Custom glassmorphic tooltip showing feature description, share%, mean |SHAP|.

**Footer:** Spearman r = 0.998 stability annotation.

**Complete Source Code:** [`frontend/src/components/ShapCard.jsx`](file:///c:/Users/Rishabh/fraud-detection-platform/frontend/src/components/ShapCard.jsx)

---

#### `frontend/src/components/CalibrationCard.jsx`
**Purpose:** Calibration reliability diagram as a Recharts multi-line chart.

**Four Lines:** Perfect Diagonal (dashed) | Raw ExtraTrees (grey) | Platt Scaling (sand) | **Isotonic Regression (purple glow, bold)**

**Bottom:** 3-card Brier score / log loss comparison grid.

**Complete Source Code:** [`frontend/src/components/CalibrationCard.jsx`](file:///c:/Users/Rishabh/fraud-detection-platform/frontend/src/components/CalibrationCard.jsx)

---

#### `frontend/src/components/CostStrategyCard.jsx`
**Purpose:** Financial cost strategy comparison as a Recharts grouped bar chart.

**Two Bar Series:** Capital Saved (\$) in purple | Residual Net Cost (\$) in sand

**Footer:** Baseline loss \$10,637.21 → Best net cost \$945.78 (91.1% reduction)

**Complete Source Code:** [`frontend/src/components/CostStrategyCard.jsx`](file:///c:/Users/Rishabh/fraud-detection-platform/frontend/src/components/CostStrategyCard.jsx)

---

#### `frontend/src/components/ModelZooLeaderboard.jsx`
**Purpose:** Sortable, filterable leaderboard of models.

**Filter Pills:** ALL / BAGGING / BOOSTING / LINEAR

**Columns:** Rank | Model Name | Family | PR-AUC | ROC-AUC | F1 | Recall | Precision | Training Time

**Rank #1 highlight:** Purple background + "Selected Champion" emerald badge.

**Complete Source Code:** [`frontend/src/components/ModelZooLeaderboard.jsx`](file:///c:/Users/Rishabh/fraud-detection-platform/frontend/src/components/ModelZooLeaderboard.jsx)

---

#### `frontend/src/components/Footer.jsx`
**Purpose:** Project attribution footer — project title, institution (IILM University SCSE), dataset attribution (ULB Worldline 284k), technology summary.

---

#### `frontend/src/data/realProjectData.js`
**Purpose:** Single source of truth for all static chart data embedded in the frontend. Contains real values derived from actual ML experiments.

| Export | Contents |
|--------|----------|
| `MODEL_META` | Champion model stats, PR-AUC, calibration method, net savings |
| `SHAP_TOP_FEATURES` | Top 11 features with mean \|SHAP\|, share%, description |
| `CALIBRATION_CURVES` | 10 reliability diagram data points per method |
| `CALIBRATION_METRICS` | Brier, log loss, ECE per method |
| `COST_STRATEGIES` | 5 decision strategies with savings/cost breakdown |
| `MODEL_ZOO_COMPARISON` | 8 models with PR-AUC, ROC-AUC, F1, Recall, Precision, training time |
| `PRESET_TRANSACTIONS` | 4 labelled test-case payloads with simulated responses |
| `BATCH_SAMPLE_TXNS` | 10 static batch entries for demonstration |

**Complete Source Code:** [`frontend/src/data/realProjectData.js`](file:///c:/Users/Rishabh/fraud-detection-platform/frontend/src/data/realProjectData.js)

---

### 3.11 `test_verify/` — Test Suite

---

#### `test_verify/test_api_suite.py`
**Purpose:** Comprehensive pytest API test suite targeting the isolated verification server at `http://127.0.0.1:8008`.

**Test Classes:**

| Class | Coverage |
|-------|----------|
| `TestDiscoveryAndHealth` | Root, health, model-info, samples, metrics endpoints |
| `TestSinglePredict` | Legit transaction, fraud signature, missing fields, invalid types, zero/negative amounts, wrong HTTP method |
| `TestBatchPredict` | Mixed batch, empty batch |
| `TestFilePredict` | Real CSV, JSON file, invalid extension, 15,000-row cap enforcement |
| `TestConsistencyAcrossEndpoints` | Exact numeric agreement (< 1e-6) between all three prediction endpoints |
| `TestSecurityAndConcurrency` | SQL injection probe, path traversal (dot-dot), 20 simultaneous concurrent requests returning identical idempotent results |

**Complete Source Code:** [`test_verify/test_api_suite.py`](file:///c:/Users/Rishabh/fraud-detection-platform/test_verify/test_api_suite.py)

---

#### `test_verify/test_fault_injection.py`
**Purpose:** "Break-it-on-purpose" fault injection tests that prove the detection pipeline fails loudly when corrupted inputs are provided. Operates on isolated copies in `test_verify/fault_env/`.

**Four Fault Scenarios:**

| Test | Injected Fault | Expected Failure |
|------|---------------|-----------------|
| `test_fault_1` | Corrupted `best_model_info.json` (invalid JSON syntax) | `JSONDecodeError` on load |
| `test_fault_2` | Inverted calibrator (output = 1 - prob) | Brier loss > 10× normal |
| `test_fault_3` | Shuffled feature column order (destroys PCA mapping) | >80% pairwise score drop; paired t-test p < 1e-15; Wilcoxon p < 1e-8 |
| `test_fault_4` | Corrupt conformal q_legit → 0.00001 | Legit coverage collapses below 50% |

**Complete Source Code:** [`test_verify/test_fault_injection.py`](file:///c:/Users/Rishabh/fraud-detection-platform/test_verify/test_fault_injection.py)

---

#### Other Test Files

| File | Purpose |
|------|---------|
| `test_confusion_matrix_1000.py` | Scores 1,000 transactions, validates confusion matrix |
| `test_regression_fixes.py` | Verifies specific bug-fix regressions (negative amount rejection, etc.) |
| `test_unit_and_pipeline.py` | Unit tests for `calibrators.py`, `conformal.py`, `shap_explain.py` helpers |
| `test_ui_selenium.py` | Selenium WebDriver UI screenshot and functional tests |
| `verify_correctness.py` | Standalone verifier for end-to-end pipeline correctness |
| `eval_policies.py` | Policy evaluation helper with financial metrics |
| `isolated_api.py` | Launches isolated FastAPI test server on port 8008 |
| `port_forwarder.py` | TCP port forwarding utility for test isolation |

---

## 4. Dependencies & Configuration

### Python Backend

**Direct Runtime Dependencies:**

| Package | Purpose |
|---------|---------|
| `fastapi` | REST API framework |
| `uvicorn` | ASGI server |
| `starlette` | Middleware (`BaseHTTPMiddleware`, `StaticFiles`) |
| `pydantic` v2 | Request/response validation |
| `numpy` | Vectorised array operations |
| `pandas` | DataFrame processing, CSV/JSON parsing |
| `scikit-learn` | `ExtraTreesClassifier`, `IsotonicRegression`, metrics |
| `imbalanced-learn` | SMOTE oversampling (training time only) |
| `joblib` | Model serialisation/deserialisation |
| `shap` | `TreeExplainer`, SHAP value computation |
| `matplotlib` | Report figure generation (`Agg` backend) |
| `scipy` 1.17.1 | Statistical tests (Spearman, t-test, Wilcoxon) |
| `xgboost` | Optional zoo model |
| `lightgbm` | Optional zoo model |
| `httpx` | HTTP client for API testing |
| `pytest` | Test runner |
| `selenium` | UI screenshot tests |

### Frontend

**Production Dependencies (`package.json`):**

| Package | Version | Purpose |
|---------|---------|---------|
| `react` | ^18.2.0 | UI library |
| `react-dom` | ^18.2.0 | DOM rendering |
| `framer-motion` | ^11.0.0 | Animation (stagger, fade, spring) |
| `recharts` | ^2.12.0 | Declarative SVG charts |

**Dev Dependencies:**

| Package | Version | Purpose |
|---------|---------|---------|
| `vite` | ^5.0.0 | Build tool + dev server |
| `@vitejs/plugin-react` | ^4.0.0 | JSX transform + HMR |
| `tailwindcss` | ^3.4.0 | Utility-first CSS |
| `postcss` | ^8.4.31 | CSS processing |
| `autoprefixer` | ^10.4.14 | Vendor prefix injection |

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `ALLOWED_ORIGINS` | `localhost:5173, localhost:3000` | Comma-separated CORS origins |
| `VITE_API_URL` | `http://localhost:8000` | Backend base URL for Vite proxy |

### File Paths (Relative to Project Root)

| Path | Purpose |
|------|---------|
| `models/best_model.joblib` | Trained classifier |
| `models/best_model_info.json` | Feature list + metadata |
| `models/calibrator.joblib` | Isotonic calibrator |
| `models/calibration_info.json` | Review cost + method |
| `models/conformal.json` | Mondrian quantiles |
| `data/processed/calibration.csv` | Validation/calibration split |
| `data/processed/test.csv` | Held-out test split |
| `src/api/feature_bounds.json` | Training distribution bounds |
| `reports/figures/` | Matplotlib PNG outputs |

---

## 5. Component Interaction & Data Flow

### 5.1 Training Pipeline (Offline, Run Once)

```
ULB Worldline Dataset (284,807 transactions)
        │
        ▼
[ Module 1: Preprocessing / Stratified Split ]
  ├── train.csv        (70%  → SMOTE-balanced → 396,554 rows)
  ├── calibration.csv  (15% → ~42,559 rows)
  └── test.csv         (15% → 42,559 rows) [LOCKED until Task F1]
        │
        ▼
[ Module 2: train_compare.py ]
  model_zoo.py → 15 classifiers trained on train.csv
  Evaluated on calibration.csv by PR-AUC
  Champion: ExtraTreesClassifier (PR-AUC = 0.8552)
  → models/best_model.joblib
  → models/best_model_info.json
        │
        ├─────────────────────┐
        ▼                     ▼
[ Module 3: shap_explain.py ] [ Module 4: calibrate.py ]
  TreeExplainer on ExtraTrees  5-fold OOF scoring
  → shap_feature_importance.csv → isotonic wins (lowest Brier)
  → shap_stability.json (r=0.998) → models/calibrator.joblib
  → 4 local case waterfall plots  → models/calibration_info.json
                                    (review_cost = $5.00)
        │
        ▼
[ Module 5: run_conformal.py ]
  OOF calibrated probabilities
  Mondrian quantiles: q_legit = 0.00255, q_fraud = 0.9992
  200-repeat validation → coverage confirmed
  → models/conformal.json
        │
        ▼
[ Task F1: final_evaluation.py ]
  First & only look at test.csv
  All official metrics generated
  → reports/final_evaluation.md
  → Figure 18 (reliability diagram)
        │
        ▼
[ Module 6: main.py ] ← loads all 5 artefacts at startup
```

### 5.2 Runtime Request Flow (Single Transaction)

```
Browser (AnalyzeSection.jsx)
  │  POST /api/predict
  │  Body: {Time, Amount, V1..V28}
  ▼
Vite Dev Server (port 5173)
  │  Proxy /api → http://localhost:8000
  ▼
FastAPI (main.py)
  │
  ├─ ContentSizeLimitMiddleware → check < 10 MB
  ├─ CORSMiddleware → check Origin
  ├─ TransactionInput.validate() → reject NaN/Inf, enforce Amount >= 0
  │
  ▼  _score_single(txn_dict, compute_shap=True)
     │
     ├─ 1. Feature extraction → np.array (1×30)
     ├─ 2. raw = model.predict_proba(X)[0, 1]
     ├─ 3. prob = apply_calibrator("isotonic", cal, [raw])
     ├─ 4. statuses, sets = predict_sets([prob], q_legit, q_fraud)
     │       → status ∈ {confident_legit, confident_fraud, uncertain, unusual}
     ├─ 5. cost_flag = (prob × amount) > $5.00
     ├─ 6. action = "REVIEW" if (cost_flag OR status ≠ "confident_legit")
     └─ 7. SHAP → top-5 by |SHAP| for fraud class
  │
  ▼  PredictResponse (JSON) → AnalyzeSection.jsx
     → Updates circular gauge, verdict badge, conformal panel, SHAP drivers
```

### 5.3 Runtime Request Flow (File Upload)

```
FileAuditScanner.jsx
  │  POST /api/predict/file
  │  Multipart: ≤ 6 MB CSV or JSON
  ▼
FastAPI predict_from_file()
  │
  ├─ Parse file: pd.read_csv(nrows=15000) or pd.read_json()
  ├─ Normalise column names (case-insensitive aliases)
  ├─ Detect optional Class column (display only, NEVER model input)
  ├─ Validate all 30 features present → HTTP 422 if missing
  ├─ Drop incomplete trailing row
  ├─ Validate all features numeric → HTTP 422 if not
  ├─ Validate Amount ≥ 0 → HTTP 422 if negative
  ├─ OOD bounds check → non-blocking warnings list
  │
  ├─ Vectorised inference (n_rows × 30 matrix):
  │    model.predict_proba(X_mat)[:, 1]           → raw_scores (n,)
  │    apply_calibrator("isotonic", cal, raw)       → calib_probs (n,)
  │    predict_sets(calib_probs, q_legit, q_fraud)  → statuses, sets
  │    combined_decision_policy(...)                → actions
  │
  ├─ Classify: FRAUD (p≥0.5 or confident_fraud)
  │            UNCERTAIN (5%≤p<50% or uncertain or exp_loss>$5)
  │            LEGIT (p<5% and exp_loss<$5)
  │
  ├─ Sort by priority; interleave round-robin; cap at 600 records
  │
  └─ Return JSON: {filename, total, fraud_count, uncertain_count,
                   legit_count, expected_loss_total, warnings, transactions[]}
  ▼
FileAuditScanner.jsx
  ├─ Renders 5-panel executive summary bento grid
  ├─ Client-side filter + search (useMemo)
  ├─ Client-side pagination (useMemo)
  └─ Renders paginated results table
```

### 5.4 Static Chart Data Flow

```
frontend/src/data/realProjectData.js  (static JS module)
  │
  ├─ SHAP_TOP_FEATURES          → ShapCard.jsx (Recharts BarChart)
  ├─ CALIBRATION_CURVES + METRICS → CalibrationCard.jsx (LineChart)
  ├─ COST_STRATEGIES            → CostStrategyCard.jsx (BarChart)
  ├─ MODEL_ZOO_COMPARISON       → ModelZooLeaderboard.jsx (filterable table)
  ├─ MODEL_META                 → HeroBanner.jsx (stat pills, hydrated by /api/metrics)
  └─ PRESET_TRANSACTIONS        → AnalyzeSection.jsx (preset buttons)
```

### 5.5 Module-to-Artefact Dependency Graph

```
                train_compare.py
                      │
                      ▼
              best_model.joblib ◄──── calibrate.py ──► calibrator.joblib
              best_model_info.json ◄─ run_conformal.py ► conformal.json
                                       calibration_info.json
                      │
                      ▼
                shap_explain.py ──► shap_feature_importance.csv
                                     shap_stability.json
                      │
                      ▼
              final_evaluation.py ──► final_evaluation.md, Figure 18
                      │
                      ▼
                  main.py (FastAPI — Module 6)
                      │
        ┌─────────────┼──────────────────┐
        ▼             ▼                  ▼
  calibrators.py  conformal.py     shap_explain.py
  apply_calibrator predict_sets    fraud_class_values()
                   combined_policy fraud_base_value()
```

### 5.6 Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **ExtraTrees over XGBoost** | Highest PR-AUC on imbalanced calibration split; faster training (5.51s vs 5.04s) with better PR-AUC score |
| **Isotonic over Platt** | Lowest Brier score (0.000403 vs 0.000428); non-parametric, handles ExtraTrees' over-confident edge probabilities better |
| **Mondrian Conformal** | Class-conditional coverage — separate error rates for rare fraud class (10%) and majority legit class (1%). Standard conformal would not control fraud coverage separately |
| **Bayes cost rule** | Theoretically optimal threshold when fraud loss = `prob × amount` and review cost is a fixed \$5.00; avoids over-reviewing micro-transactions |
| **Global `state` dict** | Avoids repeatedly loading 500 MB+ ML artefacts per request; all models loaded once at startup into process memory |
| **Pre-built TreeExplainer** | `shap.TreeExplainer(model)` construction is expensive; pre-built at startup, then `shap_values()` per request is fast |
| **Vite `/api` proxy** | Keeps frontend origin-agnostic; dev and prod share the same fetch paths without hardcoded URLs |
| **Static chart data in JS** | SHAP and calibration charts show real project results without requiring the backend; enables offline demo mode |
| **Chunk guard (6 MB)** | Prevents browser memory issues and backend OOM on very large CSV uploads |
| **200-repeat conformal validation** | Empirically proves coverage guarantees hold across random splits, not just the nominal mathematical guarantee |

---

*Documentation generated: 2026-11-19 · AegisGuard AI v2.0.0 · B.Tech CSE Major Project*
