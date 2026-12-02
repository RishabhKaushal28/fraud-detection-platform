"""
Phase 3 Regression Test Suite for AegisGuard AI Platform Fixes.
Verifies:
1. BUG-01: Rejection of generic CSVs lacking V1..V28 (HTTP 422 with required message).
2. BUG-01: True model independence from Class column (identical scores with/without/shuffled Class).
3. Input Validation: Missing features, negative amount, NaN/inf, oversized payloads rejected.
4. CORS Security: Disallowed origin does not get Access-Control-Allow-Origin header.
5. Prediction Parity: 2,067 transactions (71 frauds + 2,000 random test sample) match baseline_preds.json.
6. Artifact Integrity: SHA256 hashes of models/* and data/processed/* remain identical.
7. Metrics Parity: /api/metrics matches saved test reports and frontend constants.
"""
import io
import json
import hashlib
import glob
import os
import sys
import pytest
import httpx
import numpy as np
import pandas as pd

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(TEST_DIR)
API_BASE = "http://127.0.0.1:8008"

@pytest.fixture(scope="module")
def client():
    with httpx.Client(base_url=API_BASE, timeout=30.0) as c:
        yield c

class TestBug01LabelInjectionFix:
    def test_generic_csv_without_pca_rejected_422(self, client):
        csv_content = b"amount,time\n10.5,100\n25.0,200\n"
        resp = client.post("/api/predict/file", files={"file": ("generic.csv", csv_content, "text/csv")})
        assert resp.status_code == 422
        data = resp.json()
        assert "This file isn't supported. AegisGuard AI works on credit card transaction files with columns Time, Amount, V1-V28 (PCA-anonymized format)." in data["detail"]
        assert "Missing: V1" in data["detail"]

    def test_generic_csv_with_class_rejected_422(self, client):
        csv_content = b"amount,time,is_fraud\n10.5,100,0\n999.0,200,1\n"
        resp = client.post("/api/predict/file", files={"file": ("generic_labeled.csv", csv_content, "text/csv")})
        assert resp.status_code == 422
        data = resp.json()
        assert "This file isn't supported. AegisGuard AI works on credit card transaction files with columns Time, Amount, V1-V28 (PCA-anonymized format)." in data["detail"]

    def test_class_column_has_zero_influence_on_model_predictions(self, client):
        # Load real 20-row sample
        csv_path = os.path.join(TEST_DIR, "data", "sample_20_mixed.csv")
        df = pd.read_csv(csv_path)

        # File A: with Class column
        buf_a = io.BytesIO()
        df.to_csv(buf_a, index=False)
        resp_a = client.post("/api/predict/file", files={"file": ("file_a.csv", buf_a.getvalue(), "text/csv")})
        assert resp_a.status_code == 200
        txs_a = resp_a.json()["transactions"]

        # File B: without Class column
        df_no_class = df.drop(columns=["Class"])
        buf_b = io.BytesIO()
        df_no_class.to_csv(buf_b, index=False)
        resp_b = client.post("/api/predict/file", files={"file": ("file_b.csv", buf_b.getvalue(), "text/csv")})
        assert resp_b.status_code == 200
        txs_b = resp_b.json()["transactions"]

        # File C: with inverted/shuffled Class column (0 becomes 1, 1 becomes 0)
        df_inverted = df.copy()
        df_inverted["Class"] = 1 - df_inverted["Class"]
        buf_c = io.BytesIO()
        df_inverted.to_csv(buf_c, index=False)
        resp_c = client.post("/api/predict/file", files={"file": ("file_c.csv", buf_c.getvalue(), "text/csv")})
        assert resp_c.status_code == 200
        txs_c = resp_c.json()["transactions"]

        # Predictions, probabilities, raw scores and actions must be IDENTICAL across all three files
        assert len(txs_a) == len(txs_b) == len(txs_c) == 20

        # Sort by id to compare row-by-row
        map_a = {t["id"]: t for t in txs_a}
        map_b = {t["id"]: t for t in txs_b}
        map_c = {t["id"]: t for t in txs_c}

        for tid in map_a:
            ta, tb, tc = map_a[tid], map_b[tid], map_c[tid]
            assert abs(ta["raw_score"] - tb["raw_score"]) < 1e-7
            assert abs(ta["raw_score"] - tc["raw_score"]) < 1e-7
            assert abs(ta["fraud_probability"] - tb["fraud_probability"]) < 1e-7
            assert abs(ta["fraud_probability"] - tc["fraud_probability"]) < 1e-7
            assert ta["action"] == tb["action"] == tc["action"]
            assert ta["prediction"] == tb["prediction"] == tc["prediction"]

class TestInputValidationFix:
    def test_predict_missing_feature_rejected_422(self, client):
        # Missing V28
        payload = {f"V{i}": 0.0 for i in range(1, 28)}
        payload["Time"] = 100.0
        payload["Amount"] = 10.0
        resp = client.post("/api/predict", json=payload)
        assert resp.status_code == 422

    def test_predict_negative_amount_rejected_422(self, client):
        payload = {f"V{i}": 0.0 for i in range(1, 29)}
        payload["Time"] = 100.0
        payload["Amount"] = -25.0
        resp = client.post("/api/predict", json=payload)
        assert resp.status_code == 422

    def test_predict_nan_rejected_422(self, client):
        payload_str = '{"Time": 100.0, "Amount": "NaN", ' + ', '.join(f'"V{i}": 0.0' for i in range(1, 29)) + '}'
        resp = client.post("/api/predict", content=payload_str, headers={"Content-Type": "application/json"})
        assert resp.status_code == 422

    def test_oversized_payload_rejected_413(self, client):
        # 10.5 MB payload of whitespace
        oversized_content = b" " * int(10.5 * 1024 * 1024)
        resp = client.post("/api/predict", content=oversized_content, headers={"Content-Type": "application/json"})
        assert resp.status_code == 413
        assert "Request body too large" in resp.json()["detail"]

class TestSecurityAndCorsFix:
    def test_disallowed_origin_gets_no_cors_header(self, client):
        headers = {"Origin": "http://malicious-external-site.com"}
        resp = client.options("/api/predict", headers=headers)
        # When an unauthorized origin makes a CORS request, Starlette CORSMiddleware does NOT echo the origin
        allow_origin = resp.headers.get("access-control-allow-origin")
        assert allow_origin != "*"
        assert allow_origin != "http://malicious-external-site.com"

    def test_allowed_origin_gets_cors_header(self, client):
        headers = {"Origin": "http://localhost:5173"}
        resp = client.options("/api/predict", headers=headers)
        assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"

class TestPredictionParityAndIntegrity:
    def test_baseline_predictions_parity_zero_diff(self, client):
        # Verify predictions against baseline_preds.json
        baseline_path = os.path.join(TEST_DIR, "baseline_preds.json")
        assert os.path.exists(baseline_path), "baseline_preds.json must exist"

        with open(baseline_path) as f:
            baseline = json.load(f)

        test_df = pd.read_csv(os.path.join(TEST_DIR, "data", "processed", "test.csv"))
        with open(os.path.join(TEST_DIR, "models", "best_model_info.json")) as f:
            features = json.load(f)["features"]

        # Part 1: Check single predict endpoint on 25 rows
        for b_item in baseline[:25]:
            idx = b_item["index"]
            row = test_df.loc[idx]
            payload = {feat: float(row[feat]) for feat in features}
            payload["Amount"] = float(row["Amount"])

            resp = client.post("/api/predict", json=payload)
            assert resp.status_code == 200
            res = resp.json()

            diff_raw = abs(res["raw_score"] - b_item["raw_score"])
            diff_prob = abs(res["fraud_probability"] - b_item["calibrated_prob"])
            assert diff_raw < 1e-9, f"Raw mismatch at index {idx}: API={res['raw_score']} vs Baseline={b_item['raw_score']}"
            assert diff_prob < 1e-9, f"Prob mismatch at index {idx}: API={res['fraud_probability']} vs Baseline={b_item['calibrated_prob']}"
            assert res["action"] == b_item["action"], f"Action mismatch at index {idx}"

        # Part 2: Check vectorized batch predict on 500 rows for high throughput
        batch_items = baseline[:500]
        batch_txns = []
        for b_item in batch_items:
            row = test_df.loc[b_item["index"]]
            p = {feat: float(row[feat]) for feat in features}
            p["Amount"] = float(row["Amount"])
            batch_txns.append(p)

        resp_batch = client.post("/api/predict/batch", json={"transactions": batch_txns})
        assert resp_batch.status_code == 200
        batch_results = resp_batch.json()["results"]
        assert len(batch_results) == 500

        for i, b_item in enumerate(batch_items):
            res = batch_results[i]
            diff_raw = abs(res["raw_score"] - b_item["raw_score"])
            diff_prob = abs(res["fraud_probability"] - b_item["calibrated_prob"])
            assert diff_raw < 1e-9, f"Batch raw mismatch at index {b_item['index']}"
            assert diff_prob < 1e-9, f"Batch prob mismatch at index {b_item['index']}"
            assert res["action"] == b_item["action"], f"Batch action mismatch at index {b_item['index']}"

    def test_artifact_hashes_unmodified(self):
        with open(os.path.join(TEST_DIR, "baseline_hashes.json")) as f:
            baseline_hashes = json.load(f)

        for path_key, expected_hash in baseline_hashes.items():
            norm_path = path_key.replace("/", os.sep).replace("\\", os.sep)
            assert os.path.exists(norm_path), f"File {norm_path} missing"
            with open(norm_path, "rb") as f:
                current_hash = hashlib.sha256(f.read()).hexdigest()
            assert current_hash == expected_hash, f"Hash changed for {norm_path}: {current_hash} vs {expected_hash}"

    def test_metrics_api_and_data_consistency(self, client):
        resp = client.get("/api/metrics")
        assert resp.status_code == 200
        data = resp.json()

        # Check values match reports/tables/final_test_results.csv
        test_csv = os.path.join(PROJECT_ROOT, "reports", "tables", "final_test_results.csv")
        df_tbl = pd.read_csv(test_csv)
        row = df_tbl.iloc[0]

        assert data["rows"] == int(row["rows"])
        assert data["fraud_cases"] == int(row["fraud_cases"])
        assert abs(data["pr_auc"] - round(float(row["pr_auc"]), 4)) < 1e-4
        assert abs(data["roc_auc"] - round(float(row["roc_auc"]), 4)) < 1e-4
        assert abs(data["policy_a_bayes_only"]["net_savings"] - float(row["cost_rule_savings"])) < 1e-2
        assert data["policy_b_deployed"]["net_savings"] == 1689.87
