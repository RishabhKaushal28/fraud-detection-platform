import os
import time
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By

os.makedirs('test_verify/ui_before', exist_ok=True)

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

try:
    print('Loading Dashboard...')
    driver.get('http://127.0.0.1:5173/')
    time.sleep(2)
    
    # 1. Dashboard landing
    driver.save_screenshot('test_verify/ui_before/1_dashboard_landing.png')
    
    # 2. Metrics panel (scroll to hero banner / headline stats)
    driver.execute_script('window.scrollTo(0, 0);')
    time.sleep(0.5)
    driver.save_screenshot('test_verify/ui_before/2_metrics_panel.png')

    # 3. Model comparison / tournament leaderboard
    for el in driver.find_elements(By.TAG_NAME, 'h3'):
        if 'Tournament' in el.text or 'Model' in el.text:
            driver.execute_script("arguments[0].scrollIntoView({behavior: 'instant', block: 'center'});", el)
            break
    time.sleep(1)
    driver.save_screenshot('test_verify/ui_before/3_model_comparison.png')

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
    driver.save_screenshot('test_verify/ui_before/4_single_txn_analyzed.png')

    # 5. File audit results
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
    driver.save_screenshot('test_verify/ui_before/5_file_audit_results.png')

    # 6. SHAP tab
    for btn in driver.find_elements(By.TAG_NAME, 'button'):
        if 'SHAP Explainability' in btn.text:
            safe_click(driver, btn)
            break
    time.sleep(1)
    driver.save_screenshot('test_verify/ui_before/6_shap_tab.png')

    # 7. Calibration tab
    for btn in driver.find_elements(By.TAG_NAME, 'button'):
        if 'Cost & Calibration' in btn.text:
            safe_click(driver, btn)
            break
    time.sleep(1)
    driver.save_screenshot('test_verify/ui_before/7_calibration_tab.png')

    print('Captured all 7 BEFORE screenshots into test_verify/ui_before/')
finally:
    driver.quit()
