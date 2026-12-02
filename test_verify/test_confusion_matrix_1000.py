"""
Requirement 5: Run 1,000+ real transactions (all test set frauds + random test set legits)
through the live API /predict endpoint and compute full confusion matrix against ground truth labels.
"""
import os
import sys
import json
import httpx
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(TEST_DIR)
sys.path.insert(0, PROJECT_ROOT)

API_BASE = "http://127.0.0.1:8008"
TEST_CSV_PATH = os.path.join(TEST_DIR, "data", "processed", "test.csv")
INFO_PATH = os.path.join(TEST_DIR, "models", "best_model_info.json")

def main():
    print("=" * 80)
    print("RUNNING 1,000+ TRANSACTION SANITY EVALUATION THROUGH LIVE API")
    print("=" * 80)

    with open(INFO_PATH) as f:
        features = json.load(f)["features"]

    df_test = pd.read_csv(TEST_CSV_PATH)
    frauds = df_test[df_test["Class"] == 1]
    n_frauds = len(frauds)
    n_legits_needed = 1000 - n_frauds
    legits = df_test[df_test["Class"] == 0].sample(n=n_legits_needed, random_state=42)

    sample_1000 = pd.concat([frauds, legits]).reset_index(drop=True)
    y_true = sample_1000["Class"].to_numpy(dtype=int)

    print(f"Selected {len(sample_1000)} test transactions: {n_frauds} true frauds, {n_legits_needed} true legits.")
    print("Sending requests to http://127.0.0.1:8008/api/predict...")

    api_actions = []
    api_probs = []
    client = httpx.Client(base_url=API_BASE, timeout=30.0)

    for i, (_, row) in enumerate(sample_1000.iterrows()):
        payload = {k: float(row[k]) for k in features}
        payload["Amount"] = float(row.get("Amount", 0.0))
        payload["Time"] = float(row.get("Time", 0.0))

        resp = client.post("/api/predict", json=payload)
        assert resp.status_code == 200, f"API failed on row {i}: {resp.status_code}"
        data = resp.json()
        api_actions.append(data["action"])
        api_probs.append(data["fraud_probability"])

    api_flags = np.array([1 if a == "REVIEW" else 0 for a in api_actions])
    api_preds_prob50 = np.array([1 if p >= 0.50 else 0 for p in api_probs])

    # 1. Confusion Matrix for Probability >= 0.50 cutoff
    cm_prob = confusion_matrix(y_true, api_preds_prob50)
    tn_p, fp_p, fn_p, tp_p = cm_prob.ravel()
    prec_p = precision_score(y_true, api_preds_prob50, zero_division=0)
    rec_p = recall_score(y_true, api_preds_prob50, zero_division=0)
    f1_p = f1_score(y_true, api_preds_prob50, zero_division=0)

    # 2. Confusion Matrix for Operational Action == 'REVIEW' (Bayes Cost + Conformal combined rule)
    cm_action = confusion_matrix(y_true, api_flags)
    tn_a, fp_a, fn_a, tp_a = cm_action.ravel()
    prec_a = precision_score(y_true, api_flags, zero_division=0)
    rec_a = recall_score(y_true, api_flags, zero_division=0)
    f1_a = f1_score(y_true, api_flags, zero_division=0)

    print("\n--- RESULTS: PROBABILITY THRESHOLD >= 0.50 ---")
    print(f"Confusion Matrix: TN={tn_p}, FP={fp_p}, FN={fn_p}, TP={tp_p}")
    print(f"Precision: {prec_p:.4f}, Recall: {rec_p:.4f}, F1: {f1_p:.4f}")

    print("\n--- RESULTS: OPERATIONAL ACTION == 'REVIEW' (Bayes Risk + Conformal) ---")
    print(f"Confusion Matrix: TN={tn_a}, FP={fp_a}, FN={fn_a}, TP={tp_a}")
    print(f"Precision: {prec_a:.4f}, Recall: {rec_a:.4f}, F1: {f1_a:.4f}")

    out_file = os.path.join(TEST_DIR, "confusion_matrix_1000_results.json")
    results = {
        "n_samples": len(sample_1000),
        "true_frauds": n_frauds,
        "true_legits": n_legits_needed,
        "prob_threshold_050": {
            "TN": int(tn_p), "FP": int(fp_p), "FN": int(fn_p), "TP": int(tp_p),
            "precision": float(prec_p), "recall": float(rec_p), "f1": float(f1_p)
        },
        "operational_action_review": {
            "TN": int(tn_a), "FP": int(fp_a), "FN": int(fn_a), "TP": int(tp_a),
            "precision": float(prec_a), "recall": float(rec_a), "f1": float(f1_a)
        }
    }
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {out_file}")

if __name__ == "__main__":
    main()
