"""
Part C Script: Exhaustive Security, Edge Case, and Fabrication Probes.
Executes real HTTP requests against isolated server at http://127.0.0.1:8008.
Logs exact status codes, response bodies, and exit codes.
"""
import io
import json
import os
import sys
import time
import httpx
import numpy as np
import pandas as pd

API_BASE = "http://127.0.0.1:8008"
TEST_DIR = os.path.dirname(os.path.abspath(__file__))

def run_security_probes():
    client = httpx.Client(base_url=API_BASE, timeout=30.0)
    probes = []

    def record_probe(name, category, method, url, payload=None, files=None, headers=None):
        t0 = time.time()
        try:
            if files:
                resp = client.request(method, url, files=files, headers=headers)
            elif payload is not None and isinstance(payload, (dict, list)):
                resp = client.request(method, url, json=payload, headers=headers)
            elif payload is not None and isinstance(payload, (str, bytes)):
                resp = client.request(method, url, content=payload, headers=headers)
            else:
                resp = client.request(method, url, headers=headers)
            latency = time.time() - t0
            status = resp.status_code
            body = resp.text[:400]
        except Exception as e:
            latency = time.time() - t0
            status = "EXCEPTION"
            body = str(e)

        result = {
            "name": name,
            "category": category,
            "method": method,
            "url": url,
            "status_code": status,
            "latency_ms": round(latency * 1000, 2),
            "body_snippet": body,
            "leaks_internal_paths": ("C:\\" in body or "/home" in body or "Traceback" in body)
        }
        probes.append(result)
        print(f"[{status}] {name} ({result['latency_ms']}ms)")
        if result["leaks_internal_paths"]:
            print(f"  WARNING: Internal path/traceback detected in response!")
        return result

    print("=" * 80)
    print("STARTING PART C: EXHAUSTIVE SECURITY & EDGE CASE PROBES")
    print("=" * 80)

    # 1. SQL Injection strings
    sqli_payload = {"Amount": 100.0, "V1": 0.0, "Time": 10.0, "id": "' OR 1=1; DROP TABLE users; --"}
    record_probe("SQL Injection in JSON Field", "Security", "POST", "/api/predict", payload=sqli_payload)
    record_probe("SQL Injection in Query Params", "Security", "GET", "/api/predict?amount=100' OR '1'='1")

    # 2. Path Traversal on /figures
    record_probe("Path Traversal ../", "Security", "GET", "/figures/../../requirements.txt")
    record_probe("Path Traversal ..%2F", "Security", "GET", "/figures/..%2F..%2Frequirements.txt")
    record_probe("Path Traversal Absolute Windows Path", "Security", "GET", "/figures/C:/Windows/win.ini")

    # 3. Oversized Payload
    large_payload = {"Amount": 50.0, "padding": "A" * (5 * 1024 * 1024)} # 5MB JSON
    record_probe("Oversized JSON Payload (5MB)", "DoS / Robustness", "POST", "/api/predict", payload=large_payload)

    # 4. Wrong HTTP Methods
    for m in ["PUT", "DELETE", "PATCH", "HEAD"]:
        record_probe(f"Wrong HTTP Method ({m}) on /api/predict", "HTTP Method", m, "/api/predict", payload={"Amount": 50.0})

    # 5. Invalid JSON syntax
    bad_json = "{ Amount: 50.0, unquoted_key: invalid_json "
    record_probe("Malformed JSON Syntax", "Validation", "POST", "/api/predict", payload=bad_json, headers={"Content-Type": "application/json"})

    # 6. NaN / Infinity / Null / String in float fields
    record_probe("NaN in Amount", "Boundary", "POST", "/api/predict", payload={"Amount": float("nan")})
    record_probe("Infinity in Amount", "Boundary", "POST", "/api/predict", payload={"Amount": 1e999})
    record_probe("Null in Amount", "Boundary", "POST", "/api/predict", payload={"Amount": None})
    record_probe("String in Amount ('free')", "Boundary", "POST", "/api/predict", payload={"Amount": "free"})
    record_probe("NaN in V14 feature", "Boundary", "POST", "/api/predict", payload={"Amount": 50.0, "V14": float("nan")})
    record_probe("String in V14 ('risky')", "Boundary", "POST", "/api/predict", payload={"Amount": 50.0, "V14": "risky"})

    # 7. Negative and Zero Amounts
    record_probe("Zero Amount ($0.00)", "Boundary", "POST", "/api/predict", payload={"Amount": 0.0})
    record_probe("Negative Amount (-$500.00)", "Boundary", "POST", "/api/predict", payload={"Amount": -500.0})

    # 8. Extreme Astronomical Amount (1e12 = $1 Trillion)
    record_probe("Astronomical Amount ($1,000,000,000,000)", "Boundary", "POST", "/api/predict", payload={"Amount": 1e12})

    # 9. Missing PCA Features (Only Amount provided)
    record_probe("Missing All PCA Features (Only Amount)", "Boundary", "POST", "/api/predict", payload={"Amount": 100.0})

    # 10. Empty Batch
    record_probe("Empty Batch List ([])", "Boundary", "POST", "/api/predict/batch", payload={"transactions": []})

    # 11. 1,000+ Row Batch Timing
    txns_1000 = [{"Amount": 50.0 + i, "V14": -0.01 * i} for i in range(1000)]
    record_probe("1,000-Row Batch Timing", "Performance", "POST", "/api/predict/batch", payload={"transactions": txns_1000})

    # 12. Non-CSV Uploads
    fake_exe = b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00\xff\xff\x00\x00"
    record_probe("EXE Upload as .exe", "File Validation", "POST", "/api/predict/file", files={"file": ("malware.exe", fake_exe, "application/octet-stream")})
    record_probe("PDF Upload as .pdf", "File Validation", "POST", "/api/predict/file", files={"file": ("doc.pdf", b"%PDF-1.5...", "application/pdf")})

    # 13. Malformed CSV Syntax (uneven columns, corrupted quotes)
    bad_csv = b'Amount,V14,V12\n50.0,-2.0\n100.0,"unclosed quote,3.0,4.0\n'
    record_probe("Malformed CSV (Unclosed Quotes)", "File Validation", "POST", "/api/predict/file", files={"file": ("corrupt.csv", bad_csv, "text/csv")})

    # -------------------------------------------------------------
    # 14. BUG-01 QUANTIFICATION (GENERIC CSV FABRICATION)
    # -------------------------------------------------------------
    print("\n--- 14. QUANTIFYING BUG-01: HEURISTIC FRAUD VECTOR INJECTION ---")
    # Build generic CSV with 2 rows: exactly identical numeric features, but row 1 has Class=1, row 2 has Class=0
    # or identical CSV with vs without Class column
    generic_with_label = "Amount,price,age,tenure,Class\n100.0,50.0,35.0,2.0,1\n100.0,50.0,35.0,2.0,0\n"
    generic_without_label = "Amount,price,age,tenure\n100.0,50.0,35.0,2.0\n100.0,50.0,35.0,2.0\n"

    resp_labeled = client.post("/api/predict/file", files={"file": ("labeled.csv", generic_with_label.encode(), "text/csv")}).json()
    resp_unlabeled = client.post("/api/predict/file", files={"file": ("unlabeled.csv", generic_without_label.encode(), "text/csv")}).json()

    # Find the row that had Class=1 in labeled vs identical row in unlabeled
    # Note: files endpoint interleaves FRAUD, UNCERTAIN, LEGIT
    row_fraud_labeled = [r for r in resp_labeled["transactions"] if r["actual_class"] == 1][0]
    row_legit_labeled = [r for r in resp_labeled["transactions"] if r["actual_class"] == 0][0]
    row_unlabeled_0 = resp_unlabeled["transactions"][0]

    bug1_quant = {
        "identical_input_features": {"Amount": 100.0, "price": 50.0, "age": 35.0, "tenure": 2.0},
        "labeled_with_Class_1": {
            "fraud_probability": row_fraud_labeled["fraud_probability"],
            "prediction": row_fraud_labeled["prediction"],
            "action": row_fraud_labeled["action"],
            "raw_score": row_fraud_labeled["raw_score"]
        },
        "labeled_with_Class_0": {
            "fraud_probability": row_legit_labeled["fraud_probability"],
            "prediction": row_legit_labeled["prediction"],
            "action": row_legit_labeled["action"],
            "raw_score": row_legit_labeled["raw_score"]
        },
        "unlabeled_identical_row": {
            "fraud_probability": row_unlabeled_0["fraud_probability"],
            "prediction": row_unlabeled_0["prediction"],
            "action": row_unlabeled_0["action"],
            "raw_score": row_unlabeled_0["raw_score"]
        },
        "probability_shift_caused_by_label_alone": row_fraud_labeled["fraud_probability"] - row_unlabeled_0["fraud_probability"]
    }
    print("BUG-01 Quantification Results:")
    print(f"  When Class=1 is present: P(fraud) = {row_fraud_labeled['fraud_probability']:.4f} ({row_fraud_labeled['prediction']})")
    print(f"  When Class is absent:    P(fraud) = {row_unlabeled_0['fraud_probability']:.4f} ({row_unlabeled_0['prediction']})")
    print(f"  Difference solely from label injection: +{bug1_quant['probability_shift_caused_by_label_alone']:.4f} (+{bug1_quant['probability_shift_caused_by_label_alone']*100:.1f}% probability artificial inflation!)")

    out_file = os.path.join(TEST_DIR, "part_c_security_results.json")
    with open(out_file, "w") as f:
        json.dump({"probes": probes, "bug1_quantification": bug1_quant}, f, indent=2)
    print(f"\nSaved Part C security probes to {out_file}")

if __name__ == "__main__":
    run_security_probes()
