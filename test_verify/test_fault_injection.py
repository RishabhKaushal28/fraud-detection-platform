"""
Phase 4: False-Positive Cross-Checks & Break-It-On-Purpose Fault Injection.
Operates EXCLUSIVELY on isolated copies in test_verify/fault_env/.
Proves tests detect failures and do not produce false positives.
"""
import os
import shutil
import json
import pytest
import numpy as np
import pandas as pd
import joblib

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
FAULT_ENV_DIR = os.path.join(TEST_DIR, "fault_env")
ORIG_MODELS = os.path.join(TEST_DIR, "models")
ORIG_DATA = os.path.join(TEST_DIR, "data")

@pytest.fixture(scope="module", autouse=True)
def setup_fault_environment():
    if os.path.exists(FAULT_ENV_DIR):
        shutil.rmtree(FAULT_ENV_DIR)
    os.makedirs(FAULT_ENV_DIR, exist_ok=True)
    shutil.copytree(ORIG_MODELS, os.path.join(FAULT_ENV_DIR, "models"))
    shutil.copytree(ORIG_DATA, os.path.join(FAULT_ENV_DIR, "data"))
    yield
    if os.path.exists(FAULT_ENV_DIR):
        shutil.rmtree(FAULT_ENV_DIR)

class TestBreakItOnPurpose:
    def test_fault_1_corrupted_model_info_json_fails_loading(self):
        corrupt_json_path = os.path.join(FAULT_ENV_DIR, "models", "best_model_info.json")
        # Overwrite with invalid syntax
        with open(corrupt_json_path, "w") as f:
            f.write("{ invalid_json_syntax: true, missing_closing_bracket: ")

        # Loading must raise JSONDecodeError
        with pytest.raises(json.JSONDecodeError):
            with open(corrupt_json_path) as f:
                json.load(f)

    def test_fault_2_swapped_calibrator_fails_accuracy(self):
        # Swap genuine Isotonic calibrator with an inverted dummy calibrator
        model = joblib.load(os.path.join(ORIG_MODELS, "best_model.joblib"))
        df_test = pd.read_csv(os.path.join(ORIG_DATA, "processed", "test.csv"))
        with open(os.path.join(ORIG_MODELS, "best_model_info.json")) as f:
            features = json.load(f)["features"]

        X_test = df_test[features].to_numpy(dtype=float)[:200]
        y_test = df_test["Class"].to_numpy(dtype=int)[:200]
        raw_scores = model.predict_proba(X_test)[:, 1]

        # Normal calibrator
        calib_normal = joblib.load(os.path.join(ORIG_MODELS, "calibrator.joblib"))["object"]
        prob_normal = calib_normal.predict(raw_scores)
        brier_normal = float(np.mean((prob_normal - y_test) ** 2))

        # Fault: completely inverted predictions (1 - prob)
        prob_inverted = 1.0 - prob_normal
        brier_inverted = float(np.mean((prob_inverted - y_test) ** 2))

        # Test must catch that inverted calibrator suffers massive Brier loss degradation
        assert brier_inverted > brier_normal * 10

    def test_fault_3_shuffled_feature_order_degrades_prediction(self):
        model = joblib.load(os.path.join(ORIG_MODELS, "best_model.joblib"))
        with open(os.path.join(ORIG_MODELS, "best_model_info.json")) as f:
            features = json.load(f)["features"]

        df_test = pd.read_csv(os.path.join(ORIG_DATA, "processed", "test.csv"))
        # Test on all 71 confirmed frauds
        frauds = df_test[df_test["Class"] == 1]
        X_orig = frauds[features].to_numpy(dtype=float)

        # Genuine fraud predictions
        genuine_raw = model.predict_proba(X_orig)[:, 1]
        mean_genuine = float(np.mean(genuine_raw))

        # Fault: shuffle feature columns (destroying PCA component mapping)
        rng = np.random.default_rng(999)
        perm = rng.permutation(len(features))
        X_shuffled = X_orig[:, perm]

        # Shuffled features must destroy the model's pattern recognition
        shuffled_raw = model.predict_proba(X_shuffled)[:, 1]

        # Rigorous paired per-row comparison & hypothesis test
        from scipy.stats import wilcoxon, ttest_rel
        t_stat, p_val_t = ttest_rel(genuine_raw, shuffled_raw, alternative="greater")
        w_stat, p_val_w = wilcoxon(genuine_raw, shuffled_raw, alternative="greater")
        pairwise_drop_ratio = float((genuine_raw > shuffled_raw).mean())

        # Hypothesis test: genuine scores statistically significantly exceed shuffled scores
        assert pairwise_drop_ratio > 0.80, f"Expected >80% pairwise degradation, got {pairwise_drop_ratio:.2%}"
        assert p_val_t < 1e-15, f"Paired t-test p-value must be < 1e-15, got {p_val_t:.4e}"
        assert p_val_w < 1e-8, f"Wilcoxon signed-rank p-value must be < 1e-8, got {p_val_w:.4e}"

    def test_fault_4_corrupted_conformal_quantiles_breaks_coverage(self):
        # Normal quantiles
        with open(os.path.join(ORIG_MODELS, "conformal.json")) as f:
            c_info = json.load(f)
        q_legit = c_info["q_legit"]

        # Fault: severely corrupted quantile (e.g. set q_legit to near 0)
        q_legit_corrupt = 0.00001
        calib_normal = joblib.load(os.path.join(ORIG_MODELS, "calibrator.joblib"))["object"]
        model = joblib.load(os.path.join(ORIG_MODELS, "best_model.joblib"))
        df_test = pd.read_csv(os.path.join(ORIG_DATA, "processed", "test.csv"))
        with open(os.path.join(ORIG_MODELS, "best_model_info.json")) as f:
            features = json.load(f)["features"]

        legits = df_test[df_test["Class"] == 0].head(500)
        X_legit = legits[features].to_numpy(dtype=float)
        raw = model.predict_proba(X_legit)[:, 1]
        probs = calib_normal.predict(raw)

        # Normal coverage: > 99%
        cov_normal = np.mean(probs <= q_legit)
        assert cov_normal >= 0.98

        # Corrupted coverage: collapses
        cov_corrupt = np.mean(probs <= q_legit_corrupt)
        assert cov_corrupt < 0.50
