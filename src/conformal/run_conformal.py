"""
Module 5: Conformal Prediction Execution Script.

Runs class-conditional (Mondrian) split conformal on out-of-fold calibrated
probabilities on the validation split (without touching the test split).

Outputs:
  - models/conformal.json
  - reports/tables/conformal_repeats.csv
  - reports/tables/conformal_tradeoff.csv
  - reports/tables/conformal_set_distribution.csv
  - reports/figures/15_conformal_coverage_by_class.png
  - reports/figures/16_conformal_set_distribution.png
  - reports/figures/17_conformal_alpha_tradeoff.png
"""

import argparse
import json
import os
import sys
from datetime import datetime

# Insert project root into sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from src.calibration.calibrators import apply_calibrator, fit_calibrator
from src.conformal import conformal_plots as cplots
from src.conformal.conformal import (
    combined_decision_policy,
    compute_conformal_quantile,
    predict_sets,
)

MODEL_PATH = "models/best_model.joblib"
INFO_PATH = "models/best_model_info.json"
CALIB_PATH = "models/calibrator.joblib"
CALIB_INFO_PATH = "models/calibration_info.json"
VALID_PATH = "data/processed/calibration.csv"
MODEL_DIR = "models"
TABLE_DIR = "reports/tables"
FIG_DIR = "reports/figures"
AMOUNT_COL = "Amount"
SEED = 42


def main():
    parser = argparse.ArgumentParser(description="Run Conformal Prediction (Module 5)")
    parser.add_argument("--alpha-fraud", type=float, default=0.10,
                        help="Significance level for fraud class (default: 0.10 => 90% coverage)")
    parser.add_argument("--alpha-legit", type=float, default=0.01,
                        help="Significance level for legit class (default: 0.01 => 99% coverage)")
    parser.add_argument("--repeats", type=int, default=200,
                        help="Repeated splits for empirical coverage validation (default: 200)")
    parser.add_argument("--folds", type=int, default=5,
                        help="Stratified folds for out-of-fold calibrated probabilities (default: 5)")
    args = parser.parse_args()

    for path in (MODEL_PATH, INFO_PATH, CALIB_PATH, CALIB_INFO_PATH, VALID_PATH):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Required file '{path}' not found. Run earlier modules first.")

    with open(INFO_PATH) as f:
        model_info = json.load(f)
    with open(CALIB_INFO_PATH) as f:
        calib_info = json.load(f)

    df_valid = pd.read_csv(VALID_PATH)
    features = model_info["features"]
    X = df_valid[features]
    y = df_valid["Class"].to_numpy(dtype=int)
    amount = df_valid[AMOUNT_COL].to_numpy(dtype=float)

    model = joblib.load(MODEL_PATH)
    raw = model.predict_proba(X)[:, 1]
    best_method = calib_info["calibration_method"]
    review_cost = float(calib_info.get("review_cost", 5.0))

    print(f"Dataset: {VALID_PATH} ({len(y):,} rows, {y.sum()} frauds)")
    print(f"Model: {model_info['best_model']} | Calibration method: {best_method}")
    print(f"Target alpha_fraud: {args.alpha_fraud:.2f} (Coverage: {(1 - args.alpha_fraud)*100:.1f}%)")
    print(f"Target alpha_legit: {args.alpha_legit:.4f} (Coverage: {(1 - args.alpha_legit)*100:.1f}%)\n")

    # Step 1: Out-of-fold honest calibrated probabilities
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=SEED)
    p_cal = np.zeros(len(y), dtype=float)
    for tr, te in skf.split(raw, y):
        cal_obj = fit_calibrator(best_method, raw[tr], y[tr])
        p_cal[te] = apply_calibrator(best_method, cal_obj, raw[te])

    # Step 2: Compute nonconformity scores per class
    # For legit (class 0): score = 1 - (1 - p) = p
    # For fraud (class 1): score = 1 - p
    scores_legit = p_cal[y == 0]
    scores_fraud = 1.0 - p_cal[y == 1]

    q_legit = compute_conformal_quantile(scores_legit, args.alpha_legit)
    q_fraud = compute_conformal_quantile(scores_fraud, args.alpha_fraud)

    print("======== CONFORMAL CALIBRATION QUANTILS ========")
    print(f"q_legit (alpha={args.alpha_legit:.4f}, n={len(scores_legit):,}): {q_legit:.6f}")
    print(f"q_fraud (alpha={args.alpha_fraud:.2f}, n={len(scores_fraud):,}): {q_fraud:.6f}")

    # Step 3: Evaluate Prediction Sets on the full validation split
    statuses, sets, in_legit, in_fraud = predict_sets(p_cal, q_legit, q_fraud)
    actions = combined_decision_policy(p_cal, amount, statuses, review_cost)

    status_counts = pd.Series(statuses).value_counts().to_dict()
    action_counts = pd.Series(actions).value_counts().to_dict()

    cov_legit = float(in_legit[y == 0].mean())
    cov_fraud = float(in_fraud[y == 1].mean())

    print("\n======== VALIDATION COVERAGE & SET TYPES ========")
    print(f"Empirical Legit Coverage: {cov_legit:.4%} (Nominal target: {(1 - args.alpha_legit):.2%})")
    print(f"Empirical Fraud Coverage: {cov_fraud:.4%} (Nominal target: {(1 - args.alpha_fraud):.2%})")
    print("\nSet Type Counts:")
    for st, count in status_counts.items():
        print(f"  - {st}: {count:,} ({count / len(y):.2%})")
    print(f"Policy Actions: REVIEW = {action_counts.get('REVIEW', 0):,}, PASS = {action_counts.get('PASS', 0):,}")

    # Step 4: Validation before test set (repeated random 50/50 splits)
    print(f"\nRunning {args.repeats} repeated random splits to verify coverage honesty...")
    sss = StratifiedShuffleSplit(n_splits=args.repeats, test_size=0.5, random_state=SEED)
    repeats_data = []

    for split_idx, (cal_idx, val_idx) in enumerate(sss.split(p_cal, y)):
        y_c, p_c = y[cal_idx], p_cal[cal_idx]
        y_v, p_v = y[val_idx], p_cal[val_idx]

        q0 = compute_conformal_quantile(p_c[y_c == 0], args.alpha_legit)
        q1 = compute_conformal_quantile(1.0 - p_c[y_c == 1], args.alpha_fraud)

        _, _, v_in_0, v_in_1 = predict_sets(p_v, q0, q1)
        repeats_data.append({
            "split": split_idx + 1,
            "q_legit": q0,
            "q_fraud": q1,
            "cov_legit": float(v_in_0[y_v == 0].mean()),
            "cov_fraud": float(v_in_1[y_v == 1].mean()),
        })

    repeats_df = pd.DataFrame(repeats_data)
    os.makedirs(TABLE_DIR, exist_ok=True)
    repeats_df.to_csv(f"{TABLE_DIR}/conformal_repeats.csv", index=False)
    print(f"Repeats mean coverage: Legit = {repeats_df['cov_legit'].mean():.4%}, Fraud = {repeats_df['cov_fraud'].mean():.4%}")

    # Step 5: Alpha-legit trade-off sweep
    alphas_to_test = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10]
    tradeoff_rows = []
    for a_l in alphas_to_test:
        ql = compute_conformal_quantile(scores_legit, a_l)
        sts, _, in_l, in_f = predict_sets(p_cal, ql, q_fraud)
        acts = combined_decision_policy(p_cal, amount, sts, review_cost)
        tradeoff_rows.append({
            "alpha_legit": a_l,
            "q_legit": ql,
            "cov_legit": float(in_l[y == 0].mean()),
            "cov_fraud": float(in_f[y == 1].mean()),
            "uncertain_count": sts.count("uncertain"),
            "uncertain_pct": sts.count("uncertain") / len(y),
            "review_count": acts.count("REVIEW"),
            "review_rate": acts.count("REVIEW") / len(y),
        })
    tradeoff_df = pd.DataFrame(tradeoff_rows)
    tradeoff_df.to_csv(f"{TABLE_DIR}/conformal_tradeoff.csv", index=False)

    # Save set distribution
    set_dist_df = pd.DataFrame([
        {"status": k, "count": v, "pct": v / len(y) * 100}
        for k, v in status_counts.items()
    ])
    set_dist_df.to_csv(f"{TABLE_DIR}/conformal_set_distribution.csv", index=False)

    # Step 6: Create Figures
    print("\nGenerating Figures 15, 16, 17...")
    os.makedirs(FIG_DIR, exist_ok=True)
    cplots.plot_coverage_by_class(repeats_df, args.alpha_legit, args.alpha_fraud)
    cplots.plot_set_distribution(status_counts)
    cplots.plot_alpha_tradeoff(tradeoff_df, args.alpha_legit)

    # Step 7: Save models/conformal.json
    conformal_dict = {
        "method": "Class-conditional Mondrian Split Conformal",
        "alpha_fraud": args.alpha_fraud,
        "alpha_legit": args.alpha_legit,
        "q_fraud": q_fraud,
        "q_legit": q_legit,
        "target_coverage_fraud": 1.0 - args.alpha_fraud,
        "target_coverage_legit": 1.0 - args.alpha_legit,
        "empirical_coverage_fraud": cov_fraud,
        "empirical_coverage_legit": cov_legit,
        "review_cost": review_cost,
        "policy": "action = REVIEW if (prob * amount > review_cost) or (status != 'confident_legit') else PASS",
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    with open(f"{MODEL_DIR}/conformal.json", "w") as f:
        json.dump(conformal_dict, f, indent=2)

    print(f"\nSaved conformal parameters -> {MODEL_DIR}/conformal.json")
    print("Module 5 complete.")


if __name__ == "__main__":
    main()
