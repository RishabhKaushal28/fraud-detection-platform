import sys
import os
import json
import joblib
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath('.'))
from src.calibration.calibrators import apply_calibrator

# Load baseline predictions saved in Phase 0
with open('test_verify/baseline_preds.json', 'r') as f:
    baseline = json.load(f)

# Load model, calibrator, conformal from test_verify
model = joblib.load('test_verify/models/best_model.joblib')
calib_bundle = joblib.load('test_verify/models/calibrator.joblib')
calib_obj = calib_bundle['object']
calib_method = calib_bundle.get('method', 'isotonic')

with open('test_verify/models/conformal.json', 'r') as f:
    conf = json.load(f)

q_legit = conf['q_legit']
q_fraud = conf['q_fraud']

# Load test data
test_df = pd.read_csv('test_verify/data/processed/test.csv')
features = list(model.feature_names_in_)

indices = [item['index'] for item in baseline]
sub_df = test_df.loc[indices, features]

raw_scores = model.predict_proba(sub_df)[:, 1]
cal_scores = apply_calibrator(calib_method, calib_obj, raw_scores)
amounts = test_df.loc[indices, 'Amount'].values

# Conformal sets
in_legit = cal_scores <= q_legit
in_fraud = cal_scores >= (1.0 - q_fraud)

max_raw_diff = 0.0
max_cal_diff = 0.0
mismatched_status = 0
mismatched_action = 0

for i, item in enumerate(baseline):
    raw_p = float(raw_scores[i])
    cal_p = float(cal_scores[i])
    
    leg = bool(in_legit[i])
    fr = bool(in_fraud[i])
    if leg and fr:
        status = "uncertain"
    elif fr:
        status = "confident_fraud"
    elif leg:
        status = "confident_legit"
    else:
        status = "empty_set"
        
    expected_loss = cal_p * float(amounts[i])
    action = "REVIEW" if (expected_loss > 5.0 or status != "confident_legit") else "PASS"
    
    max_raw_diff = max(max_raw_diff, abs(raw_p - item['raw_score']))
    max_cal_diff = max(max_cal_diff, abs(cal_p - item['calibrated_prob']))
    if status != item['status']:
        mismatched_status += 1
    if action != item['action']:
        mismatched_action += 1

print(f"Total baseline samples checked: {len(baseline)}")
print(f"Max raw_score difference: {max_raw_diff:.10e}")
print(f"Max calibrated_score difference: {max_cal_diff:.10e}")
print(f"Mismatched status count: {mismatched_status}")
print(f"Mismatched action count: {mismatched_action}")

assert max_raw_diff < 1e-9, f"Raw score drift detected: {max_raw_diff}"
assert max_cal_diff < 1e-9, f"Calibrated score drift detected: {max_cal_diff}"
assert mismatched_status == 0, f"Status drift detected: {mismatched_status}"
assert mismatched_action == 0, f"Action drift detected: {mismatched_action}"
print("VERIFICATION SUCCESS: Exact zero drift against Phase 0 baseline predictions!")
