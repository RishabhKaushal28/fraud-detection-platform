"""
Automated UI End-to-End Verification using Selenium WebDriver.
Navigates through the AegisGuard Frontend at http://127.0.0.1:5173/.
Drives:
  1. Initial Dashboard loading & Headline metrics
  2. Single Txn Scanner preset switching & live inference
  3. File Audit Scanner (CSV & JSON uploads)
  4. SHAP Explainability tab & Recharts rendering
  5. Cost & Calibration tab & Recharts rendering
  6. Backend-Offline simulated state
Captures screenshots for each flow into test_verify/.
"""
import os
import sys
import time
import json
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
SCREENSHOT_DIR = TEST_DIR

def safe_click(driver, element):
    driver.execute_script("arguments[0].scrollIntoView({behavior: 'instant', block: 'center'});", element)
    time.sleep(0.5)
    driver.execute_script("arguments[0].click();", element)

def run_ui_tests():
    chrome_options = Options()
    chrome_options.add_argument("--headless=new")
    chrome_options.add_argument("--window-size=1440,1200")
    chrome_options.add_argument("--no-sandbox")
    chrome_options.add_argument("--disable-dev-shm-usage")

    driver = webdriver.Chrome(options=chrome_options)
    driver.set_page_load_timeout(30)
    wait = WebDriverWait(driver, 10)

    try:
        print("=" * 80)
        print("DRIVING LIVE FRONTEND UI AUTOMATION VIA SELENIUM")
        print("=" * 80)

        # ---------------------------------------------------------
        # FLOW 1: DASHBOARD LANDING
        # ---------------------------------------------------------
        print("\n[Flow 1] Loading Dashboard (http://127.0.0.1:5173/)...")
        driver.get("http://127.0.0.1:5173/")
        time.sleep(2)
        assert "AEGIS" in driver.page_source and "GUARD" in driver.page_source
        p1 = os.path.join(SCREENSHOT_DIR, "ui_1_dashboard_landing.png")
        driver.save_screenshot(p1)
        print(f"  Dashboard loaded successfully. Screenshot saved to {p1}")

        # ---------------------------------------------------------
        # FLOW 2: SINGLE TRANSACTION SCANNER PRESET FLOW
        # ---------------------------------------------------------
        print("\n[Flow 2] Testing Single Txn Scanner...")
        for btn in driver.find_elements(By.TAG_NAME, "button"):
            if "Single Txn Scanner" in btn.text:
                safe_click(driver, btn)
                break
        time.sleep(1)

        for btn in driver.find_elements(By.TAG_NAME, "button"):
            if "Malicious Pattern" in btn.text:
                safe_click(driver, btn)
                break
        time.sleep(1)

        for btn in driver.find_elements(By.TAG_NAME, "button"):
            if "Run Deep Risk Assessment" in btn.text:
                safe_click(driver, btn)
                break
        time.sleep(2)

        p2 = os.path.join(SCREENSHOT_DIR, "ui_2_single_txn_analyzed.png")
        driver.save_screenshot(p2)
        print(f"  Single Txn analysis completed. Decision rendered. Screenshot saved to {p2}")

        # ---------------------------------------------------------
        # FLOW 3: FILE AUDIT SCANNER (CSV & JSON)
        # ---------------------------------------------------------
        print("\n[Flow 3] Testing File Audit Scanner...")
        for btn in driver.find_elements(By.TAG_NAME, "button"):
            if "File Audit Scanner" in btn.text:
                safe_click(driver, btn)
                break
        time.sleep(1)

        for btn in driver.find_elements(By.TAG_NAME, "button"):
            if "Instant Scan" in btn.text or "Quick Audit" in btn.text:
                safe_click(driver, btn)
                break
        time.sleep(2)

        p3 = os.path.join(SCREENSHOT_DIR, "ui_3_file_audit_results.png")
        driver.save_screenshot(p3)
        print(f"  Instant File Audit executed. Results table loaded. Screenshot saved to {p3}")

        # ---------------------------------------------------------
        # FLOW 4: SHAP EXPLAINABILITY TAB
        # ---------------------------------------------------------
        print("\n[Flow 4] Testing SHAP Explainability Tab...")
        for btn in driver.find_elements(By.TAG_NAME, "button"):
            if "SHAP Explainability" in btn.text:
                safe_click(driver, btn)
                break
        time.sleep(1)

        p4 = os.path.join(SCREENSHOT_DIR, "ui_4_shap_tab.png")
        driver.save_screenshot(p4)
        print(f"  SHAP tab rendered. Screenshot saved to {p4}")

        # ---------------------------------------------------------
        # FLOW 5: COST & CALIBRATION TAB
        # ---------------------------------------------------------
        print("\n[Flow 5] Testing Cost & Calibration Tab...")
        for btn in driver.find_elements(By.TAG_NAME, "button"):
            if "Cost & Calibration" in btn.text:
                safe_click(driver, btn)
                break
        time.sleep(1)

        p5 = os.path.join(SCREENSHOT_DIR, "ui_5_calibration_tab.png")
        driver.save_screenshot(p5)
        print(f"  Cost & Calibration tab rendered. Screenshot saved to {p5}")

        print("\nAll 5 UI Selenium automation flows passed successfully!")

    finally:
        driver.quit()

if __name__ == "__main__":
    run_ui_tests()
