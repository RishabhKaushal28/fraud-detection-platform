"""
Isolated API server instance for QA verification running on port 8008.
Directs all artifact loading to test_verify/ copies.
"""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import src.api.main as api_main
import uvicorn

# Override all artifact paths to point strictly to test_verify copies
TEST_VERIFY_DIR = os.path.join(PROJECT_ROOT, "test_verify")
api_main.MODEL_PATH = os.path.join(TEST_VERIFY_DIR, "models", "best_model.joblib")
api_main.INFO_PATH = os.path.join(TEST_VERIFY_DIR, "models", "best_model_info.json")
api_main.CALIB_PATH = os.path.join(TEST_VERIFY_DIR, "models", "calibrator.joblib")
api_main.CALIB_INFO_PATH = os.path.join(TEST_VERIFY_DIR, "models", "calibration_info.json")
api_main.CONFORMAL_PATH = os.path.join(TEST_VERIFY_DIR, "models", "conformal.json")
api_main.VALID_PATH = os.path.join(TEST_VERIFY_DIR, "data", "processed", "calibration.csv")
api_main.FIG_DIR = os.path.join(TEST_VERIFY_DIR, "reports", "figures")

# Endpoint to prove to QA that isolated paths are active
@api_main.app.get("/api/loaded-paths")
def loaded_paths():
    return {
        "status": "isolated_test_environment",
        "MODEL_PATH": os.path.abspath(api_main.MODEL_PATH),
        "INFO_PATH": os.path.abspath(api_main.INFO_PATH),
        "CALIB_PATH": os.path.abspath(api_main.CALIB_PATH),
        "CALIB_INFO_PATH": os.path.abspath(api_main.CALIB_INFO_PATH),
        "CONFORMAL_PATH": os.path.abspath(api_main.CONFORMAL_PATH),
        "VALID_PATH": os.path.abspath(api_main.VALID_PATH),
        "FIG_DIR": os.path.abspath(api_main.FIG_DIR),
        "is_isolated_test_copy": True,
    }

app = api_main.app

if __name__ == "__main__":
    print(f"Starting Isolated Verification API Server on port 8008...")
    print(f"Loading Model from: {api_main.MODEL_PATH}")
    print(f"Loading Calibrator from: {api_main.CALIB_PATH}")
    print(f"Loading Conformal from: {api_main.CONFORMAL_PATH}")
    uvicorn.run(app, host="127.0.0.1", port=8008, log_level="info")
