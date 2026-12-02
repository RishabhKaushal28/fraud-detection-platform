import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from src.calibration.calibrators import apply_calibrator, fit_calibrator
from src.conformal.conformal import compute_conformal_quantile

df_valid = pd.read_csv('data/processed/calibration.csv')
with open('models/best_model_info.json') as f:
    features = json.load(f)['features']
with open('models/calibration_info.json') as f:
    method = json.load(f)['calibration_method']

X = df_valid[features]
y = df_valid['Class'].to_numpy(dtype=int)
model = joblib.load('models/best_model.joblib')
raw = model.predict_proba(X)[:, 1]

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
p_cal = np.zeros(len(y), dtype=float)
for tr, te in skf.split(raw, y):
    cal_obj = fit_calibrator(method, raw[tr], y[tr])
    p_cal[te] = apply_calibrator(method, cal_obj, raw[te])

scores_legit = p_cal[y == 0]
scores_fraud = 1.0 - p_cal[y == 1]

q_legit = compute_conformal_quantile(scores_legit, 0.01)
q_fraud = compute_conformal_quantile(scores_fraud, 0.10)

with open('models/conformal.json') as f:
    stored = json.load(f)

print(f"Computed q_legit: {q_legit:.16f}")
print(f"Stored   q_legit: {stored['q_legit']:.16f}")
print(f"Diff     q_legit: {abs(q_legit - stored['q_legit'])}")
print()
print(f"Computed q_fraud: {q_fraud:.16f}")
print(f"Stored   q_fraud: {stored['q_fraud']:.16f}")
print(f"Diff     q_fraud: {abs(q_fraud - stored['q_fraud'])}")
print()
print("Exact Match:", q_legit == stored['q_legit'] and q_fraud == stored['q_fraud'])
