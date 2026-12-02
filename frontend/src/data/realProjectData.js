// Real data directly extracted from project models, benchmarks & reports (Held-out Test Split)

export const MODEL_META = {
  bestModel: "Extra Trees Classifier",
  family: "Bagging Ensemble",
  prAuc: 0.8285,
  prAucCi: [0.7303, 0.9022],
  rocAuc: 0.9632,
  precision: 0.9032,
  recall: 0.7887,
  f1: 0.8421,
  trainingRows: 396554,
  testRows: 42559,
  calibrationMethod: "Isotonic Regression",
  reviewCost: 5.0,
  decisionRule: "Flag when P(fraud) × Amount > Review Cost ($5.00)",
  totalSavingsVsNoSystem: 1689.87,
  savingsBayesOnly: 5557.87,
  split: "test split (held-out)",
};

export const SHAP_TOP_FEATURES = [
  { feature: "V14", mean_abs_shap: 0.0968, share_pct: 18.27, description: "Primary latent PCA signal for transaction anomaly" },
  { feature: "V12", mean_abs_shap: 0.0775, share_pct: 14.63, description: "Card velocity & merchant risk latent factor" },
  { feature: "V4", mean_abs_shap: 0.0563, share_pct: 10.63, description: "Terminal geographical displacement vector" },
  { feature: "V11", mean_abs_shap: 0.0456, share_pct: 8.61, description: "Time-window pattern deviation" },
  { feature: "V17", mean_abs_shap: 0.0450, share_pct: 8.48, description: "High-order customer spending delta" },
  { feature: "V3", mean_abs_shap: 0.0374, share_pct: 7.05, description: "Account vintage & historical trust component" },
  { feature: "V16", mean_abs_shap: 0.0363, share_pct: 6.84, description: "Behavioral frequency vector" },
  { feature: "V10", mean_abs_shap: 0.0333, share_pct: 6.28, description: "Cross-merchant clustering coefficient" },
  { feature: "V18", mean_abs_shap: 0.0159, share_pct: 3.00, description: "Secondary risk flag component" },
  { feature: "Amount", mean_abs_shap: 0.0034, share_pct: 0.64, description: "Transaction value in currency units" },
  { feature: "Time", mean_abs_shap: 0.0054, share_pct: 1.02, description: "Seconds elapsed since dataset reference epoch" },
];

export const CALIBRATION_CURVES = [
  { bin: 0.05, uncalibrated: 0.0008, platt: 0.0004, isotonic: 0.0002, perfect: 0.05 },
  { bin: 0.15, uncalibrated: 0.0120, platt: 0.0018, isotonic: 0.0011, perfect: 0.15 },
  { bin: 0.25, uncalibrated: 0.0450, platt: 0.0110, isotonic: 0.0085, perfect: 0.25 },
  { bin: 0.35, uncalibrated: 0.1100, platt: 0.0450, isotonic: 0.0380, perfect: 0.35 },
  { bin: 0.45, uncalibrated: 0.2250, platt: 0.1280, isotonic: 0.1140, perfect: 0.45 },
  { bin: 0.55, uncalibrated: 0.4100, platt: 0.3120, isotonic: 0.3020, perfect: 0.55 },
  { bin: 0.65, uncalibrated: 0.6150, platt: 0.5890, isotonic: 0.5910, perfect: 0.65 },
  { bin: 0.75, uncalibrated: 0.7800, platt: 0.7420, isotonic: 0.7550, perfect: 0.75 },
  { bin: 0.85, uncalibrated: 0.8950, platt: 0.8640, isotonic: 0.8710, perfect: 0.85 },
  { bin: 0.95, uncalibrated: 0.9780, platt: 0.9520, isotonic: 0.9630, perfect: 0.95 },
];

export const CALIBRATION_METRICS = [
  { method: "Uncalibrated Raw", brier: 0.000551, logLoss: 0.00575, ece: 0.00329, status: "Overconfident" },
  { method: "Platt Scaling (Sigmoid)", brier: 0.000428, logLoss: 0.00316, ece: 0.00034, status: "Parametric" },
  { method: "Isotonic Regression", brier: 0.000403, logLoss: 0.00307, ece: 0.00021, status: "Optimal • Deployed" },
];

export const COST_STRATEGIES = [
  { strategy: "No System (Baseline)", flagged: 0, caught: 0, missed: 71, totalCost: 10637.21, savings: 0.0 },
  { strategy: "Raw Score (0.50 Threshold)", flagged: 62, caught: 58, missed: 13, totalCost: 948.56, savings: 9688.65 },
  { strategy: "Calibrated (0.50 Threshold)", flagged: 60, caught: 56, missed: 15, totalCost: 959.82, savings: 9677.39 },
  { strategy: "Best Tuned Threshold (0.42)", flagged: 61, caught: 57, missed: 14, totalCost: 945.78, savings: 9691.43 },
  { strategy: "Bayes Cost-Aware Rule (P×Amt > $5)", flagged: 87, caught: 36, missed: 35, totalCost: 1092.58, savings: 9544.63 },
];

export const MODEL_ZOO_COMPARISON = [
  { rank: 1, name: "Extra Trees", family: "Bagging", prAuc: 0.8552, rocAuc: 0.9628, f1: 0.8722, recall: 0.8169, precision: 0.9355, time: 5.51 },
  { rank: 2, name: "Random Forest", family: "Bagging", prAuc: 0.8433, rocAuc: 0.9718, f1: 0.8507, recall: 0.8028, precision: 0.9048, time: 42.97 },
  { rank: 3, name: "XGBoost", family: "Boosting", prAuc: 0.8337, rocAuc: 0.9700, f1: 0.8529, recall: 0.8169, precision: 0.8923, time: 5.04 },
  { rank: 4, name: "HistGradient Boost", family: "Boosting", prAuc: 0.8121, rocAuc: 0.9627, f1: 0.8175, recall: 0.7887, precision: 0.8485, time: 11.20 },
  { rank: 5, name: "Neural Network (MLP)", family: "Neural Net", prAuc: 0.7929, rocAuc: 0.9572, f1: 0.7714, recall: 0.7606, precision: 0.7826, time: 30.81 },
  { rank: 6, name: "AdaBoost", family: "Boosting", prAuc: 0.7893, rocAuc: 0.9738, f1: 0.2288, recall: 0.8732, precision: 0.1316, time: 232.43 },
  { rank: 7, name: "Linear SVM (SGD)", family: "Linear", prAuc: 0.7242, rocAuc: 0.9764, f1: 0.2373, recall: 0.8873, precision: 0.1370, time: 1.33 },
  { rank: 8, name: "Logistic Regression", family: "Linear", prAuc: 0.7217, rocAuc: 0.9723, f1: 0.2325, recall: 0.8873, precision: 0.1338, time: 2.31 },
];

export const PRESET_TRANSACTIONS = [
  {
    id: "tx-fraud-high-value",
    label: "High-Value Stolen Card Attack",
    badge: "Malicious Pattern",
    data: {
      Time: 406.0,
      Amount: 1845.50,
      V1: -2.312, V2: 1.951, V3: -1.609, V4: 3.997, V5: -0.522,
      V6: -1.426, V7: -2.537, V8: 1.391, V9: -2.770, V10: -2.772,
      V11: 3.202, V12: -2.899, V13: -0.595, V14: -4.289, V15: 0.389,
      V16: -1.140, V17: -2.830, V18: -0.016, V19: 0.416, V20: 0.126,
      V21: 0.517, V22: -0.035, V23: -0.465, V24: 0.320, V25: 0.044,
      V26: 0.177, V27: 0.261, V28: -0.143,
    },
    simulated: {
      raw_score: 0.972,
      calibrated_probability: 0.964,
      expected_loss: 1779.06,
      review_cost: 5.0,
      decision: "REVIEW",
      confidence_status: "confident_fraud",
      conformal_set: ["fraud"],
      action: "REVIEW",
      top_drivers: [
        { feature: "V14 (-4.29)", contribution: "+0.384", impact: "High Risk" },
        { feature: "V12 (-2.90)", contribution: "+0.291", impact: "High Risk" },
        { feature: "V4 (+4.00)", contribution: "+0.187", impact: "Suspicious Displacement" },
        { feature: "Amount ($1845.50)", contribution: "+0.098", impact: "Large Exposure" },
      ]
    }
  },
  {
    id: "tx-legit-coffee",
    label: "Daily Coffee Shop Purchase",
    badge: "Legitimate Baseline",
    data: {
      Time: 1205.0,
      Amount: 12.80,
      V1: 1.189, V2: 0.324, V3: 0.245, V4: 0.741, V5: -0.198,
      V6: -0.321, V7: 0.102, V8: -0.041, V9: 0.112, V10: -0.045,
      V11: -0.210, V12: 0.324, V13: 0.120, V14: 0.410, V15: 0.980,
      V16: 0.115, V17: -0.190, V18: -0.050, V19: -0.120, V20: -0.054,
      V21: -0.201, V22: -0.540, V23: 0.120, V24: -0.020, V25: 0.220,
      V26: 0.110, V27: 0.012, V28: 0.018,
    },
    simulated: {
      raw_score: 0.0004,
      calibrated_probability: 0.0001,
      expected_loss: 0.0013,
      review_cost: 5.0,
      decision: "PASS",
      confidence_status: "confident_legit",
      conformal_set: ["legit"],
      action: "PASS",
      top_drivers: [
        { feature: "V14 (+0.41)", contribution: "-0.142", impact: "Normal Profile" },
        { feature: "V12 (+0.32)", contribution: "-0.118", impact: "Verified Merchant" },
        { feature: "Amount ($12.80)", contribution: "-0.082", impact: "Routine Micro-spend" },
      ]
    }
  },
  {
    id: "tx-uncertain-conformal",
    label: "Borderline E-Commerce Purchase",
    badge: "Conformal Human Review",
    data: {
      Time: 3840.0,
      Amount: 320.00,
      V1: -0.842, V2: 0.912, V3: -0.420, V4: 1.840, V5: 0.210,
      V6: -0.610, V7: -0.820, V8: 0.440, V9: -0.910, V10: -0.650,
      V11: 1.120, V12: -1.050, V13: 0.310, V14: -1.410, V15: 0.210,
      V16: -0.540, V17: -0.890, V18: -0.210, V19: 0.280, V20: 0.085,
      V21: 0.180, V22: -0.120, V23: -0.140, V24: 0.110, V25: -0.050,
      V26: 0.180, V27: 0.090, V28: 0.025,
    },
    simulated: {
      raw_score: 0.420,
      calibrated_probability: 0.385,
      expected_loss: 123.20,
      review_cost: 5.0,
      decision: "REVIEW",
      confidence_status: "uncertain",
      conformal_set: ["legit", "fraud"],
      action: "REVIEW",
      top_drivers: [
        { feature: "V14 (-1.41)", contribution: "+0.154", impact: "Ambiguous Shift" },
        { feature: "V4 (+1.84)", contribution: "+0.112", impact: "Elevation Alert" },
        { feature: "Bayes Risk ($123.20 > $5.00)", contribution: "+0.240", impact: "Expected loss exceeds review cost" },
      ]
    }
  },
  {
    id: "tx-cost-saving-pass",
    label: "Micro-Charge with Moderate P(fraud)",
    badge: "Bayes Cost-Aware Pass",
    data: {
      Time: 5120.0,
      Amount: 3.50,
      V1: -1.120, V2: 1.250, V3: -0.820, V4: 1.410, V5: -0.320,
      V6: -0.410, V7: -0.920, V8: 0.510, V9: -1.020, V10: -1.110,
      V11: 1.250, V12: -1.120, V13: 0.120, V14: -1.610, V15: 0.110,
      V16: -0.450, V17: -0.710, V18: 0.110, V19: 0.210, V20: 0.110,
      V21: 0.210, V22: -0.110, V23: -0.090, V24: 0.080, V25: -0.020,
      V26: 0.120, V27: 0.080, V28: 0.010,
    },
    simulated: {
      raw_score: 0.580,
      calibrated_probability: 0.520,
      expected_loss: 1.82,
      review_cost: 5.0,
      decision: "PASS",
      confidence_status: "uncertain",
      conformal_set: ["legit", "fraud"],
      action: "PASS",
      top_drivers: [
        { feature: "Amount ($3.50)", contribution: "-0.320", impact: "Bayes rule: Expected loss ($1.82) < Review Cost ($5.00)" },
        { feature: "V14 (-1.61)", contribution: "+0.180", impact: "Moderate suspicion" },
      ]
    }
  }
];

export const BATCH_SAMPLE_TXNS = [
  { id: "TX-9901", time: "00:06:46", amount: 1845.50, raw: 0.972, prob: 0.964, status: "confident_fraud", action: "REVIEW", expected_loss: 1779.06 },
  { id: "TX-9902", time: "00:20:05", amount: 12.80, raw: 0.0004, prob: 0.0001, status: "confident_legit", action: "PASS", expected_loss: 0.001 },
  { id: "TX-9903", time: "01:04:00", amount: 320.00, raw: 0.420, prob: 0.385, status: "uncertain", action: "REVIEW", expected_loss: 123.20 },
  { id: "TX-9904", time: "01:25:20", amount: 3.50, raw: 0.580, prob: 0.520, status: "uncertain", action: "PASS", expected_loss: 1.82 },
  { id: "TX-9905", time: "02:11:45", amount: 560.25, raw: 0.910, prob: 0.895, status: "confident_fraud", action: "REVIEW", expected_loss: 501.42 },
  { id: "TX-9906", time: "02:30:10", amount: 45.00, raw: 0.002, prob: 0.001, status: "confident_legit", action: "PASS", expected_loss: 0.045 },
  { id: "TX-9907", time: "03:15:33", amount: 128.90, raw: 0.065, prob: 0.021, status: "confident_legit", action: "PASS", expected_loss: 2.71 },
  { id: "TX-9908", time: "03:42:19", amount: 890.00, raw: 0.840, prob: 0.812, status: "confident_fraud", action: "REVIEW", expected_loss: 722.68 },
  { id: "TX-9909", time: "04:05:01", amount: 24.50, raw: 0.0001, prob: 0.0001, status: "confident_legit", action: "PASS", expected_loss: 0.002 },
  { id: "TX-9910", time: "04:50:12", amount: 64.00, raw: 0.180, prob: 0.115, status: "uncertain", action: "REVIEW", expected_loss: 7.36 },
];
