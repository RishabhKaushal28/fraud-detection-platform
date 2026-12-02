import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import joblib
import json
from src.calibration.calibrators import apply_calibrator
from src.conformal.conformal import predict_sets, combined_decision_policy

cal_df = pd.read_csv('data/processed/calibration.csv')
test_df = pd.read_csv('data/processed/test.csv')

with open('models/best_model_info.json') as f:
    features = json.load(f)['features']
with open('models/conformal.json') as f:
    conf = json.load(f)
calib_bundle = joblib.load('models/calibrator.joblib')
model = joblib.load('models/best_model.joblib')

calibrator = calib_bundle['object']
method = calib_bundle['method']
q_l = conf['q_legit']
q_f = conf['q_fraud']

def evaluate(df, name):
    X = df[features].values
    y = df['Class'].values
    amt = df['Amount'].values
    raw = model.predict_proba(X)[:, 1]
    probs = apply_calibrator(method, calibrator, raw)
    statuses, _, _, _ = predict_sets(probs, q_l, q_f)
    base_loss = float((y * amt).sum())

    # Combined decision policy as implemented in src/conformal/conformal.py
    comb_actions = combined_decision_policy(probs, amt, statuses, 5.0)
    comb_flags = np.array([a == "REVIEW" for a in comb_actions])

    # Direct Bayes rule
    bayes_flags = (probs * amt > 5.0)

    # Policy C: Cost threshold $2.50
    p_c_flags = (probs * amt > 2.50)

    # Policy D: Prob >= 0.35 OR Bayes
    p_d_flags = (probs >= 0.35) | (probs * amt > 5.0)

    # Policy E: Conformal fraud set or Bayes
    p_e_flags = (statuses == "confident_fraud") | (probs * amt > 5.0)

    policies = {
        "Policy A (Bayes-only, review_cost=$5.00)": bayes_flags,
        "Policy B (Deployed Combined: Bayes + Conformal)": comb_flags,
        "Policy C (Tuned Bayes, review_cost=$2.50)": p_c_flags,
        "Policy D (Hybrid: Prob >= 0.35 OR Bayes)": p_d_flags,
        "Policy E (Confident Fraud OR Bayes)": p_e_flags,
    }

    print(f"=== {name} (Rows: {len(df):,}, Frauds: {y.sum()}, Baseline Loss: ${base_loss:,.2f}) ===")
    for pname, flags in policies.items():
        reviews = int(flags.sum())
        caught = int(((flags == 1) & (y == 1)).sum())
        missed = int(((flags == 0) & (y == 1)).sum())
        fp = int(((flags == 1) & (y == 0)).sum())
        rev_cost = reviews * 5.0
        missed_mask = (flags == 0) & (y == 1)
        missed_loss = float(amt[missed_mask].sum())
        net_cost = rev_cost + missed_loss
        savings = base_loss - net_cost
        rec = caught / max(y.sum(), 1)
        prec = caught / max(reviews, 1)
        print(f"  {pname}:")
        print(f"    Reviews: {reviews:,} (FP: {fp:,}, Caught: {caught}/{y.sum()} = {rec:.1%}, Prec: {prec:.2%})")
        print(f"    Review Cost: ${rev_cost:,.2f} | Missed Fraud Loss: ${missed_loss:,.2f}")
        print(f"    Net System Cost: ${net_cost:,.2f} | Net Savings: ${savings:,.2f} (Recovery: {savings/base_loss:.1%})")

evaluate(cal_df, "CALIBRATION SPLIT (Tuning / Selection Pool)")
print()
evaluate(test_df, "TEST SPLIT (Held-Out Final Evaluation)")
