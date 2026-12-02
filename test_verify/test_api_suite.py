"""
Comprehensive API test suite targeting the isolated verification server at port 8008.
Tests all endpoints, input boundary values, security probes, concurrency, and consistency.
"""
import io
import json
import os
import sys
import threading
import concurrent.futures
import pytest
import httpx
import pandas as pd

API_BASE = "http://127.0.0.1:8008"
TEST_DIR = os.path.dirname(os.path.abspath(__file__))

@pytest.fixture(scope="module")
def client():
    with httpx.Client(base_url=API_BASE, timeout=20.0) as c:
        yield c

class TestDiscoveryAndHealth:
    def test_root_endpoints(self, client):
        for route in ["/", "/api"]:
            resp = client.get(route)
            assert resp.status_code == 200
            data = resp.json()
            assert data["service"] == "AegisGuard AI Fraud Detection API"
            assert data["status"] == "online"

    def test_health_endpoints(self, client):
        for route in ["/health", "/api/health"]:
            resp = client.get(route)
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "healthy"
            assert data["model"] == "ExtraTreesClassifier"
            assert data["calibration"] == "isotonic"
            assert data["conformal"] == "active"
            assert data["review_cost"] == 5.0

    def test_model_info_endpoints(self, client):
        for route in ["/model-info", "/api/model-info"]:
            resp = client.get(route)
            assert resp.status_code == 200
            data = resp.json()
            assert "model" in data
            assert "calibration" in data
            assert "conformal" in data
            assert data["model"]["best_model"] in ["Extra Trees", "ExtraTreesClassifier"]
            assert len(data["model"]["features"]) == 30

    def test_samples_endpoints(self, client):
        for route in ["/samples", "/api/samples"]:
            resp = client.get(route)
            assert resp.status_code == 200
            data = resp.json()
            assert data["count"] == 10
            assert len(data["samples"]) == 10

    def test_metrics_endpoints(self, client):
        for route in ["/metrics", "/api/metrics"]:
            resp = client.get(route)
            assert resp.status_code == 200
            data = resp.json()
            assert data["dataset_split"] == "test"
            assert data["rows"] == 42559
            assert data["fraud_cases"] == 71
            assert data["pr_auc"] == 0.8285
            assert "policy_a_bayes_only" in data
            assert "policy_b_deployed" in data
            assert data["policy_b_deployed"]["net_savings"] == 1689.87

class TestSinglePredict:
    def test_predict_legit_transaction(self, client):
        payload = {f"V{i}": 0.0 for i in range(1, 29)}
        payload["Amount"] = 25.0
        payload["Time"] = 1000.0
        resp = client.post("/api/predict", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["fraud_probability"] < 0.10
        assert data["action"] in ["PASS", "REVIEW"]
        assert "confidence" in data
        assert "shap_explanation" in data
        assert len(data["shap_explanation"]["top_features"]) == 5

    def test_predict_fraud_signature(self, client):
        payload = {f"V{i}": 0.0 for i in range(1, 29)}
        payload["Time"] = 500.0
        payload["V14"] = -5.0
        payload["V12"] = -4.0
        payload["V4"] = 4.0
        payload["Amount"] = 100.0
        resp = client.post("/api/predict", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["fraud_probability"] > 0.20
        assert data["action"] == "REVIEW"

    def test_predict_missing_amount_raises_422(self, client):
        # Amount is required in TransactionInput
        payload = {"V1": 0.5, "V2": -0.2}
        resp = client.post("/api/predict", json=payload)
        assert resp.status_code == 422

    def test_predict_invalid_amount_type_raises_422(self, client):
        payload = {"Amount": "one_million_dollars"}
        resp = client.post("/api/predict", json=payload)
        assert resp.status_code == 422

    def test_predict_zero_and_negative_amount(self, client):
        # Valid transaction with zero amount
        payload_zero = {f"V{i}": 0.0 for i in range(1, 29)}
        payload_zero["Time"] = 100.0
        payload_zero["Amount"] = 0.0
        resp_zero = client.post("/api/predict", json=payload_zero)
        assert resp_zero.status_code == 200
        assert resp_zero.json()["expected_loss"] == 0.0

        # Negative amount is strictly rejected with HTTP 422 under Input Validation Fix
        payload_neg = {f"V{i}": 0.0 for i in range(1, 29)}
        payload_neg["Time"] = 100.0
        payload_neg["Amount"] = -50.0
        resp_neg = client.post("/api/predict", json=payload_neg)
        assert resp_neg.status_code == 422

    def test_predict_unsupported_http_method(self, client):
        resp = client.put("/api/predict", json={"Amount": 10.0})
        assert resp.status_code == 405

class TestBatchPredict:
    def test_batch_predict_mixed_list(self, client):
        base_txn = {f"V{i}": 0.0 for i in range(1, 29)}
        base_txn["Time"] = 100.0
        txns = [
            dict(base_txn, Amount=10.0, V14=0.0),
            dict(base_txn, Amount=500.0, V14=-5.0, V12=-4.0, V4=4.0),
            dict(base_txn, Amount=5.0, V14=1.0)
        ]
        resp = client.post("/api/predict/batch", json={"transactions": txns})
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 3
        assert len(data["results"]) == 3
        assert data["total_amount"] == 515.0
        assert data["flagged_count"] >= 1

    def test_batch_predict_empty_list(self, client):
        resp = client.post("/api/predict/batch", json={"transactions": []})
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 0
        assert data["total_amount"] == 0.0

class TestFilePredict:
    def test_predict_from_real_csv_file(self, client):
        csv_path = os.path.join(TEST_DIR, "data", "sample_20_mixed.csv")
        with open(csv_path, "rb") as f:
            content = f.read()
        resp = client.post("/api/predict/file", files={"file": ("sample.csv", content, "text/csv")})
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_transactions"] == 20
        assert data["fraud_count"] + data["uncertain_count"] + data["legit_count"] == 20
        assert len(data["transactions"]) == 20

    def test_predict_from_json_file(self, client):
        base_txn = {f"V{i}": 0.0 for i in range(1, 29)}
        base_txn["Time"] = 100.0
        sample_records = [
            dict(base_txn, Amount=10.0, V1=0.1, V14=0.0),
            dict(base_txn, Amount=100.0, V1=-1.2, V14=-4.5)
        ]
        json_bytes = json.dumps(sample_records).encode("utf-8")
        resp = client.post("/api/predict/file", files={"file": ("test.json", json_bytes, "application/json")})
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_transactions"] == 2

    def test_predict_from_invalid_extension(self, client):
        txt_bytes = b"header1,header2\nval1,val2"
        resp = client.post("/api/predict/file", files={"file": ("test.txt", txt_bytes, "text/plain")})
        assert resp.status_code == 400
        assert "Only CSV and JSON files are supported" in resp.json()["detail"]

    def test_file_row_cap_at_15000(self, client):
        # Create valid CSV with all 30 features and 15,010 rows
        header = "Time," + ",".join(f"V{i}" for i in range(1, 29)) + ",Amount"
        row_str = "100.0," + ",".join(["0.0"] * 28) + ",50.0"
        lines = [header] + [row_str] * 15010
        csv_data = "\n".join(lines).encode("utf-8")
        resp = client.post("/api/predict/file", files={"file": ("large.csv", csv_data, "text/csv")})
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_transactions"] == 15000

class TestConsistencyAcrossEndpoints:
    def test_exact_numeric_consistency_predict_batch_file(self, client):
        csv_path = os.path.join(TEST_DIR, "data", "sample_20_mixed.csv")
        df = pd.read_csv(csv_path)

        # 1. File predict
        with open(csv_path, "rb") as f:
            f_resp = client.post("/api/predict/file", files={"file": ("sample.csv", f.read(), "text/csv")}).json()
        file_map = {t["id"]: t for t in f_resp["transactions"]}

        # 2. Batch predict
        features = [c for c in df.columns if c != "Class"]
        batch_payload = {"transactions": [{k: float(row[k]) for k in features} for _, row in df.iterrows()]}
        b_resp = client.post("/api/predict/batch", json=batch_payload).json()

        # 3. Single predict for each row
        for idx, row in df.iterrows():
            txn_id = f"TXN-{1001 + idx}"
            file_txn = file_map[txn_id]
            batch_txn = b_resp["results"][idx]
            single_payload = {k: float(row[k]) for k in features}
            single_txn = client.post("/api/predict", json=single_payload).json()

            # Verify identical raw_score and fraud_probability within 1e-6
            assert abs(file_txn["raw_score"] - single_txn["raw_score"]) < 1e-6
            assert abs(batch_txn["raw_score"] - single_txn["raw_score"]) < 1e-6
            assert abs(file_txn["fraud_probability"] - single_txn["fraud_probability"]) < 1e-6
            assert abs(batch_txn["fraud_probability"] - single_txn["fraud_probability"]) < 1e-6

class TestSecurityAndConcurrency:
    def test_sql_injection_probe(self, client):
        sqli_payload = {
            "Amount": 100.0,
            "Time": 50.0,
            "V1": 0.0
        }
        # Path injection in query or headers
        resp = client.get("/api/predict?id=1%27%20OR%20%271%27=%271")
        # Method not allowed or not found, never 500 SQL crash
        assert resp.status_code in [404, 405]

    def test_path_traversal_figures(self, client):
        # Attempt to escape reports/figures
        resp = client.get("/figures/../../requirements.txt")
        # StaticFiles raises 404 or 400 for dot-dot path traversal
        assert resp.status_code in [404, 400]

    def test_concurrency_20_simultaneous_requests(self, client):
        payload = {f"V{i}": 0.0 for i in range(1, 29)}
        payload["Time"] = 100.0
        payload["Amount"] = 50.0
        payload["V14"] = -2.0
        payload["V12"] = -1.5
        def send_req():
            with httpx.Client(base_url=API_BASE, timeout=15.0) as local_c:
                r = local_c.post("/api/predict", json=payload)
                return r.status_code, r.json()["fraud_probability"]

        with concurrent.futures.ThreadPoolExecutor(max_workers=20) as executor:
            futures = [executor.submit(send_req) for _ in range(20)]
            results = [f.result() for f in futures]

        statuses = [r[0] for r in results]
        probs = [r[1] for r in results]
        assert all(s == 200 for s in statuses)
        # All concurrent identical requests must return identical idempotent probabilities
        assert all(abs(p - probs[0]) < 1e-6 for p in probs)
