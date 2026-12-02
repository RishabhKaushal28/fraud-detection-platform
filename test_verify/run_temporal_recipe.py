import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score

print("Loading raw creditcard.csv...")
df_raw = pd.read_csv("data/raw/creditcard.csv")
df_clean = df_raw.drop_duplicates().sort_values(by="Time").reset_index(drop=True)

n = len(df_clean)
n_train = int(n * 0.70)
n_calib = int(n * 0.15)
n_test = n - n_train - n_calib

train_df = df_clean.iloc[:n_train]
calib_df = df_clean.iloc[n_train:n_train + n_calib]
test_df = df_clean.iloc[n_train + n_calib:]

features = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

X_train, y_train = train_df[features], train_df["Class"]
X_calib, y_calib = calib_df[features], calib_df["Class"]
X_test, y_test = test_df[features], test_df["Class"]

t_min_train, t_max_train = train_df["Time"].min(), train_df["Time"].max()
t_min_test, t_max_test = test_df["Time"].min(), test_df["Time"].max()

print(f"Total dataset: {n:,} rows over {df_clean['Time'].max():,.0f} seconds (~{df_clean['Time'].max()/3600:.1f} hours)")
print(f"Chronological Train Split: {len(train_df):,} rows, {y_train.sum()} frauds ({y_train.mean():.4%}), Time [{t_min_train:.0f}s - {t_max_train:.0f}s]")
print(f"Chronological Calib Split: {len(calib_df):,} rows, {y_calib.sum()} frauds ({y_calib.mean():.4%})")
print(f"Chronological Test Split:  {len(test_df):,} rows, {y_test.sum()} frauds ({y_test.mean():.4%}), Time [{t_min_test:.0f}s - {t_max_test:.0f}s]")

# Exact Project Recipe: SMOTE on Train Split only
print("\nApplying SMOTE on training split...")
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

# Exact Model Architecture: ExtraTreesClassifier(n_estimators=100, min_samples_leaf=2, random_state=42)
print("Training ExtraTreesClassifier(n_estimators=100, min_samples_leaf=2, random_state=42)...")
clf = ExtraTreesClassifier(n_estimators=100, min_samples_leaf=2, n_jobs=-1, random_state=42)
clf.fit(X_train_res, y_train_res)

# Calibration with Isotonic Regression on Calibration Split
print("Fitting Isotonic Calibrator on Calibration Split...")
raw_calib = clf.predict_proba(X_calib)[:, 1]
iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
iso.fit(raw_calib, y_calib)

# Evaluation on Future Test Split
print("Evaluating on Future Chronological Test Split...")
raw_test = clf.predict_proba(X_test)[:, 1]
cal_test = iso.predict(raw_test)

pr_auc_raw = average_precision_score(y_test, raw_test)
pr_auc_cal = average_precision_score(y_test, cal_test)
roc_auc = roc_auc_score(y_test, raw_test)

# Bootstrap 95% Confidence Interval for PR-AUC (1,000 resamples)
print("Computing Bootstrap 95% CI (1,000 resamples)...")
rng = np.random.default_rng(42)
n_eval = len(y_test)
y_arr = y_test.to_numpy()
boot_pr_aucs = []

for _ in range(1000):
    idx = rng.choice(n_eval, size=n_eval, replace=True)
    if y_arr[idx].sum() > 0:
        boot_pr_aucs.append(average_precision_score(y_arr[idx], raw_test[idx]))

ci_low = np.percentile(boot_pr_aucs, 2.5)
ci_high = np.percentile(boot_pr_aucs, 97.5)

print("\n=== TEMPORAL SPLIT RESULTS ===")
print(f"Chronological PR-AUC (Raw):        {pr_auc_raw:.4f}")
print(f"Chronological PR-AUC 95% CI:       [{ci_low:.4f}, {ci_high:.4f}]")
print(f"Chronological PR-AUC (Calibrated): {pr_auc_cal:.4f}")
print(f"Chronological ROC-AUC:             {roc_auc:.4f}")
print(f"Comparison: Random Split Test PR-AUC was 0.8285 [0.7303, 0.9022]")
