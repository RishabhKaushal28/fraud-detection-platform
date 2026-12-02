"""
Unit tests for data preprocessing, calibration, conformal prediction, and SHAP explainability.
"""
import pytest
import numpy as np
import pandas as pd
import math
import os
import sys

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(TEST_DIR)
sys.path.insert(0, PROJECT_ROOT)

from data.preprocess import check_quality, clean_data, three_way_split, balance_training_data
from src.calibration.calibrators import _logit, fit_calibrator, apply_calibrator, reliability_table, calibration_metrics
from src.conformal.conformal import compute_conformal_quantile, predict_sets, combined_decision_policy
from src.explain.shap_explain import fraud_class_values, fraud_base_value, stability_check

class TestDataPreprocessing:
    def test_clean_data_removes_duplicates(self):
        df = pd.DataFrame({
            "Time": [0.0, 1.0, 0.0],
            "Amount": [10.0, 20.0, 10.0],
            "Class": [0, 1, 0]
        })
        cleaned = clean_data(df)
        assert len(cleaned) == 2
        assert cleaned.iloc[0]["Amount"] == 10.0
        assert cleaned.iloc[1]["Amount"] == 20.0

    def test_three_way_split_stratification(self):
        # 1000 rows: 100 fraud (10%), 900 legit
        np.random.seed(42)
        df = pd.DataFrame(np.random.randn(1000, 5), columns=[f"V{i}" for i in range(1, 6)])
        df["Amount"] = 100.0
        df["Class"] = [1] * 100 + [0] * 900
        X_train, y_train, X_calib, y_calib, X_test, y_test = three_way_split(df)

        assert len(X_train) == 700
        assert len(X_calib) == 150
        assert len(X_test) == 150

        # Fraud ratio should be exactly 10% in each split
        assert y_train.sum() == 70
        assert y_calib.sum() == 15
        assert y_test.sum() == 15

    def test_balance_training_data_smote(self):
        np.random.seed(42)
        X_train = pd.DataFrame(np.random.randn(100, 4), columns=["V1", "V2", "V3", "Amount"])
        # 90 legit, 10 fraud
        y_train = pd.Series([0] * 90 + [1] * 10)
        X_res, y_res = balance_training_data(X_train, y_train)

        assert len(y_res) == 180
        assert y_res.sum() == 90
        assert (len(y_res) - y_res.sum()) == 90

class TestCalibrationUnits:
    def test_logit_clipping(self):
        # 0.0, 1.0, and extreme values should be safely clipped by EPS
        probs = [0.0, 1.0, -0.5, 1.5, 0.5]
        res = _logit(probs)
        assert res.shape == (5, 1)
        assert not np.isnan(res).any()
        assert not np.isinf(res).any()
        assert math.isclose(float(res[4, 0]), 0.0, abs_tol=1e-5)

    def test_fit_and_apply_calibrator_isotonic(self):
        raw = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9])
        y = np.array([0, 0, 0, 1, 1, 1])
        calib = fit_calibrator("isotonic", raw, y)
        probs = apply_calibrator("isotonic", calib, np.array([0.15, 0.75]))
        assert len(probs) == 2
        assert probs[0] <= probs[1]
        assert 0.0 <= probs[0] <= 1.0

    def test_fit_calibrator_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown calibration method"):
            fit_calibrator("bayesian_magic", np.array([0.5]), np.array([1]))

    def test_calibration_metrics_brier_and_logloss(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([0.0, 0.0, 1.0, 1.0])
        metrics = calibration_metrics(y, p)
        assert metrics["brier"] == 0.0
        assert metrics["log_loss"] < 1e-4
        assert metrics["ece"] == 0.0

class TestConformalUnits:
    def test_compute_conformal_quantile_formula(self):
        # n = 99, alpha = 0.10
        # rank = ceil((99 + 1) * 0.90) = 90
        scores = np.linspace(0.01, 0.99, 99)
        q = compute_conformal_quantile(scores, 0.10)
        assert math.isclose(q, scores[89], abs_tol=1e-6)

    def test_compute_conformal_quantile_empty_scores(self):
        q = compute_conformal_quantile(np.array([]), 0.10)
        assert q == 1.0

    def test_predict_sets_categorization(self):
        q_legit = 0.05
        q_fraud = 0.90
        # p = 0.01: s_legit = 0.01 <= 0.05 (in legit); s_fraud = 0.99 > 0.90 (not in fraud) => confident_legit
        # p = 0.99: s_legit = 0.99 > 0.05; s_fraud = 0.01 <= 0.90 => confident_fraud
        # p = 0.03: s_legit = 0.03 <= 0.05; s_fraud = 0.97 > 0.90 => confident_legit
        # p = 0.07: s_legit = 0.07 > 0.05; s_fraud = 0.93 > 0.90 => unusual ({})
        probs = np.array([0.01, 0.99, 0.07])
        statuses, sets, in_legit, in_fraud = predict_sets(probs, q_legit, q_fraud)
        assert statuses[0] == "confident_legit"
        assert sets[0] == ["legit"]
        assert statuses[1] == "confident_fraud"
        assert sets[1] == ["fraud"]
        assert statuses[2] == "unusual"
        assert sets[2] == []

    def test_combined_decision_policy_rules(self):
        probs = [0.001, 0.10, 0.001]
        amounts = [100.0, 100.0, 100.0]
        # prob * amt = 0.10 <= 5.0 and confident_legit => PASS
        # prob * amt = 10.0 > 5.0 => REVIEW
        # prob * amt = 0.10 <= 5.0 but uncertain => REVIEW
        statuses = ["confident_legit", "confident_legit", "uncertain"]
        actions = combined_decision_policy(probs, amounts, statuses, review_cost=5.0)
        assert actions == ["PASS", "REVIEW", "REVIEW"]

class TestShapUnits:
    def test_fraud_class_values_shape_normalization(self):
        # 3D array (rows, features, classes)
        arr3d = np.ones((10, 5, 2))
        arr3d[:, :, 1] = 2.5
        normed = fraud_class_values(arr3d)
        assert normed.shape == (10, 5)
        assert (normed == 2.5).all()

        # List of 2 arrays [legit_vals, fraud_vals]
        list_arr = [np.zeros((10, 5)), np.ones((10, 5)) * 3.5]
        normed_list = fraud_class_values(list_arr)
        assert normed_list.shape == (10, 5)
        assert (normed_list == 3.5).all()

    def test_fraud_base_value_scalar_and_vector(self):
        assert fraud_base_value([0.1, 0.9]) == 0.9
        assert fraud_base_value(0.75) == 0.75

    def test_stability_check_identical_splits(self):
        # Synthetic shap matrix where feature 0 dominates
        shap_mat = np.zeros((100, 10))
        shap_mat[:, 0] = 5.0
        shap_mat[:, 1] = 3.0
        stab = stability_check(shap_mat, [f"V{i}" for i in range(10)], seed=42)
        assert stab["rows_per_half"] == 50
        assert stab["top10_overlap"] == 10
        assert stab["spearman_rank_correlation"] > 0.95
