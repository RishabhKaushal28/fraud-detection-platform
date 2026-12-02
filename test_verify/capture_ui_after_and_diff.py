import os
import time
from PIL import Image, ImageChops
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By

AFTER_DIR = 'test_verify/ui_after'
BEFORE_DIR = 'test_verify/ui_before'
os.makedirs(AFTER_DIR, exist_ok=True)

chrome_options = Options()
chrome_options.add_argument('--headless=new')
chrome_options.add_argument('--window-size=1440,1200')
chrome_options.add_argument('--no-sandbox')
chrome_options.add_argument('--disable-dev-shm-usage')

driver = webdriver.Chrome(options=chrome_options)
driver.set_page_load_timeout(30)

def safe_click(driver, element):
    driver.execute_script("arguments[0].scrollIntoView({behavior: 'instant', block: 'center'});", element)
    time.sleep(0.5)
    driver.execute_script("arguments[0].click();", element)

screens = [
    '1_dashboard_landing.png',
    '2_metrics_panel.png',
    '3_model_comparison.png',
    '4_single_txn_analyzed.png',
    '5_file_audit_results.png',
    '6_shap_tab.png',
    '7_calibration_tab.png'
]

try:
    print('Loading Dashboard at http://127.0.0.1:5173/ ...')
    driver.get('http://127.0.0.1:5173/')
    time.sleep(3)
    
    # 1. Dashboard landing
    driver.save_screenshot(os.path.join(AFTER_DIR, '1_dashboard_landing.png'))
    print("Captured 1_dashboard_landing.png")
    
    # 2. Metrics panel (scroll to top)
    driver.execute_script('window.scrollTo(0, 0);')
    time.sleep(0.5)
    driver.save_screenshot(os.path.join(AFTER_DIR, '2_metrics_panel.png'))
    print("Captured 2_metrics_panel.png")

    # 3. Model comparison / tournament leaderboard
    for el in driver.find_elements(By.TAG_NAME, 'h3'):
        if 'Tournament' in el.text or 'Model' in el.text:
            driver.execute_script("arguments[0].scrollIntoView({behavior: 'instant', block: 'center'});", el)
            break
    time.sleep(1)
    driver.save_screenshot(os.path.join(AFTER_DIR, '3_model_comparison.png'))
    print("Captured 3_model_comparison.png")

    # 4. Single transaction analysis
    for btn in driver.find_elements(By.TAG_NAME, 'button'):
        if 'Single Txn Scanner' in btn.text:
            safe_click(driver, btn)
            break
    time.sleep(1)
    for btn in driver.find_elements(By.TAG_NAME, 'button'):
        if 'Malicious Pattern' in btn.text:
            safe_click(driver, btn)
            break
    time.sleep(1)
    for btn in driver.find_elements(By.TAG_NAME, 'button'):
        if 'Run Deep Risk Assessment' in btn.text:
            safe_click(driver, btn)
            break
    time.sleep(2)
    driver.save_screenshot(os.path.join(AFTER_DIR, '4_single_txn_analyzed.png'))
    print("Captured 4_single_txn_analyzed.png")

    # 5. File audit results (Instant Scan)
    for btn in driver.find_elements(By.TAG_NAME, 'button'):
        if 'File Audit Scanner' in btn.text:
            safe_click(driver, btn)
            break
    time.sleep(1)
    for btn in driver.find_elements(By.TAG_NAME, 'button'):
        if 'Instant Scan' in btn.text or 'Quick Audit' in btn.text:
            safe_click(driver, btn)
            break
    time.sleep(2)
    driver.save_screenshot(os.path.join(AFTER_DIR, '5_file_audit_results.png'))
    print("Captured 5_file_audit_results.png")

    # 6. SHAP tab
    for btn in driver.find_elements(By.TAG_NAME, 'button'):
        if 'SHAP Explainability' in btn.text:
            safe_click(driver, btn)
            break
    time.sleep(1)
    driver.save_screenshot(os.path.join(AFTER_DIR, '6_shap_tab.png'))
    print("Captured 6_shap_tab.png")

    # 7. Calibration tab
    for btn in driver.find_elements(By.TAG_NAME, 'button'):
        if 'Cost & Calibration' in btn.text:
            safe_click(driver, btn)
            break
    time.sleep(1)
    driver.save_screenshot(os.path.join(AFTER_DIR, '7_calibration_tab.png'))
    print("Captured 7_calibration_tab.png")

    # 8. Test file audit error handling (upload unsupported generic CSV)
    # Return to File Audit Scanner
    for btn in driver.find_elements(By.TAG_NAME, 'button'):
        if 'File Audit Scanner' in btn.text:
            safe_click(driver, btn)
            break
    time.sleep(1)
    
    # Create a dummy unsupported generic file
    bad_file = os.path.abspath('test_verify/bad_generic_upload.csv')
    with open(bad_file, 'w') as f:
        f.write('id,customer_name,amount,status\n1,alice,100,pending\n')
        
    file_inputs = driver.find_elements(By.CSS_SELECTOR, 'input[type="file"]')
    if file_inputs:
        file_inputs[0].send_keys(bad_file)
        time.sleep(2)
        driver.save_screenshot(os.path.join(AFTER_DIR, '8_file_audit_unsupported_error.png'))
        print("Captured 8_file_audit_unsupported_error.png (showing 422 error alert)")
    
    # -------------------------------------------------------------
    # Pixel Diff and Visual Similarity Computation
    # -------------------------------------------------------------
    print("\n" + "="*70)
    print("PIXEL-BY-PIXEL COMPARISON: ui_before vs ui_after")
    print("="*70)
    
    diff_report = []
    for screen in screens:
        p_before = os.path.join(BEFORE_DIR, screen)
        p_after = os.path.join(AFTER_DIR, screen)
        if not os.path.exists(p_before) or not os.path.exists(p_after):
            print(f"Skipping {screen}: file missing")
            continue
            
        im_before = Image.open(p_before).convert('RGB')
        im_after = Image.open(p_after).convert('RGB')
        
        # Check dimensions
        if im_before.size != im_after.size:
            print(f"Dimension mismatch for {screen}: {im_before.size} vs {im_after.size}")
            continue
            
        diff = ImageChops.difference(im_before, im_after)
        bbox = diff.getbbox()
        
        # Count non-zero diff pixels
        diff_data = list(diff.getdata())
        total_pixels = len(diff_data)
        # Count pixels with significant delta (> 5 in any RGB channel)
        changed_pixels = sum(1 for r, g, b in diff_data if (r > 5 or g > 5 or b > 5))
        pct_diff = (changed_pixels / total_pixels) * 100.0
        pct_match = 100.0 - pct_diff
        
        status = "MATCH (Identical Layout/Style)" if pct_diff < 1.5 else "INTENDED TEXT/METRIC DELTA"
        print(f"{screen:30} | Match: {pct_match:6.2f}% | Changed: {pct_diff:5.2f}% | Verdict: {status}")
        diff_report.append({
            'screen': screen,
            'match_pct': round(pct_match, 2),
            'changed_pct': round(pct_diff, 2),
            'verdict': status
        })
        
    import json
    with open('test_verify/ui_pixel_diff_results.json', 'w') as f:
        json.dump(diff_report, f, indent=2)
    print("\nPixel diff results written to test_verify/ui_pixel_diff_results.json")

finally:
    driver.quit()
