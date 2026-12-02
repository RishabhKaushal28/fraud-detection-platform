"""
Module 4: probability calibration + cost-aware decisions.

1. Compares three ways of turning the model's score into an honest probability
   (raw, Platt scaling, isotonic regression), judged on held-out folds.
2. Chooses the best one and saves it for later modules.
3. Replaces the fixed 0.5 cutoff with a cost-aware rule:
       flag a transaction only if  P(fraud) x amount  >  cost of reviewing it
   (this is the Bayes minimum risk rule from the Bahnsen et al. paper in our references).
4. Compares the strategies in money, and checks how sensitive the result is
   to the assumed review cost.

Run from the project root:
    python src/calibration/calibrate.py
    python src/calibration/calibrate.py --review-cost 10
"""

import argparse
import json
import os
import sys
from datetime import datetime

# Make "from src...." imports work when running this file directly.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.calibration import calibration_plots as cplots
from src.calibration.calibrators import (
    METHODS, apply_calibrator, calibration_metrics, fit_calibrator, reliability_table,
)

MODEL_PATH = "models/best_model.joblib"
INFO_PATH = "models/best_model_info.json"
VALID_PATH = "data/processed/calibration.csv"
TABLE_DIR = "reports/tables"
MODEL_DIR = "models"
AMOUNT_COL = "Amount"
SEED = 42
SENSITIVITY_COSTS = [1, 2, 5, 10, 25, 50]


def cost_breakdown(y, amount, flag, review_cost):
    """Money cost of a decision rule.

    - every flagged transaction is reviewed by a person (costs review_cost)
    - a missed fraud costs the whole transaction amount
    - correctly passed legitimate transactions cost nothing
    """
    flag = np.asarray(flag, dtype=bool)
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum())
    review_total = review_cost * (tp + fp)
    missed_loss = float(amount[(~flag) & (y == 1)].sum())
    return {"flagged": tp + fp, "caught_fraud": tp, "missed_fraud": fn, "false_alarms": fp,
            "review_cost_total": review_total, "missed_loss": missed_loss,
            "total_cost": review_total + missed_loss}


def best_fixed_threshold(y, amount, prob, review_cost, grid):
    costs = np.array([cost_breakdown(y, amount, prob >= t, review_cost)["total_cost"] for t in grid])
    k = int(np.argmin(costs))
    return float(grid[k]), float(costs[k]), costs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--review-cost", type=float, default=5.0,
                        help="assumed cost of a person reviewing one alert (same units as Amount)")
    parser.add_argument("--folds", type=int, default=5, help="folds for out-of-fold calibration scoring")
    args = parser.parse_args()
    c = args.review_cost

    for path in (MODEL_PATH, INFO_PATH, VALID_PATH):
        if not os.path.exists(path):
            raise FileNotFoundError(f"'{path}' not found. Finish Modules 1 and 2 first.")

    with open(INFO_PATH) as f:
        info = json.load(f)
    df = pd.read_csv(VALID_PATH)
    if AMOUNT_COL not in df.columns:
        raise SystemExit(f"Column '{AMOUNT_COL}' not found. The cost rule needs the transaction amount; "
                         "change AMOUNT_COL at the top of this file to your dataset's amount column.")
    X = df[info["features"]]
    y = df["Class"].to_numpy()
    amount = df[AMOUNT_COL].to_numpy(dtype=float)

    model = joblib.load(MODEL_PATH)
    if not hasattr(model, "predict_proba"):
        raise SystemExit("The saved model has no predict_proba, so its scores cannot be calibrated.")
    raw = model.predict_proba(X)[:, 1]
    print(f"Model: {info['best_model']} | validation rows: {len(y):,} | fraud: {int(y.sum())} "
          f"({y.mean():.3%}) | assumed review cost: {c:g}\n")

    # ---------------- Part 1: calibration, judged on held-out folds ----------------
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=SEED)
    oof = {m: np.zeros(len(y)) for m in METHODS}
    for tr, te in skf.split(raw, y):
        for m in METHODS:
            obj = fit_calibrator(m, raw[tr], y[tr])
            oof[m][te] = apply_calibrator(m, obj, raw[te])

    metrics = {m: calibration_metrics(y, oof[m]) for m in METHODS}
    tables = {m: reliability_table(y, oof[m]) for m in METHODS}
    best_method = min(METHODS, key=lambda m: metrics[m]["brier"])

    cal_df = pd.DataFrame(metrics).T.reset_index().rename(columns={"index": "method"})
    cal_df["chosen"] = cal_df["method"] == best_method
    os.makedirs(TABLE_DIR, exist_ok=True)
    cal_df.to_csv(f"{TABLE_DIR}/calibration_comparison.csv", index=False)
    print("======== CALIBRATION (scored on held-out folds) ========")
    print(cal_df.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    print(f"\nChosen method (lowest Brier score): {best_method}")

    final_obj = fit_calibrator(best_method, raw, y)   # fitted on all rows, for later modules
    p_cal = oof[best_method]                          # honest probabilities for the cost analysis

    # ---------------- Part 2: cost of each decision strategy ----------------
    grid = np.unique(np.concatenate([np.linspace(0, 1, 201), np.logspace(-4, 0, 120)]))
    best_t, best_cost, sweep_costs = best_fixed_threshold(y, amount, p_cal, c, grid)
    no_system = float(amount[y == 1].sum())

    strategies = {
        "No system (all fraud missed)": np.zeros(len(y), dtype=bool),
        "Default 0.5 on raw scores": raw >= 0.5,
        "0.5 on calibrated probabilities": p_cal >= 0.5,
        "Best fixed threshold (tuned)": p_cal >= best_t,
        "Cost-aware rule": p_cal * amount > c,
    }
    rows = []
    for name, flag in strategies.items():
        r = cost_breakdown(y, amount, flag, c)
        r["strategy"] = name
        r["saving_vs_no_system"] = no_system - r["total_cost"]
        rows.append(r)
    cost_df = pd.DataFrame(rows)[["strategy", "flagged", "caught_fraud", "missed_fraud", "false_alarms",
                                  "review_cost_total", "missed_loss", "total_cost", "saving_vs_no_system"]]
    cost_df.to_csv(f"{TABLE_DIR}/cost_comparison.csv", index=False)
    print("\n======== COST OF EACH STRATEGY (currency units of Amount) ========")
    print(cost_df.to_string(index=False, float_format=lambda v: f"{v:,.1f}"))
    print(f"\nBest single fixed threshold: {best_t:.4f} (tuned on this same data, so slightly optimistic)")

    # ---------------- Part 3: sensitivity to the assumed review cost ----------------
    sens_rows, savings = [], {"Default 0.5 on raw scores": [], "Cost-aware rule": [],
                              "Best fixed threshold (tuned)": []}
    for rc in SENSITIVITY_COSTS:
        d = cost_breakdown(y, amount, raw >= 0.5, rc)["total_cost"]
        a = cost_breakdown(y, amount, p_cal * amount > rc, rc)["total_cost"]
        _, b, _ = best_fixed_threshold(y, amount, p_cal, rc, grid)
        for key, val in zip(savings, (d, a, b)):
            savings[key].append(no_system - val)
        sens_rows.append({"review_cost": rc, "default_0.5_saving": no_system - d,
                          "cost_aware_saving": no_system - a, "best_fixed_saving": no_system - b})
    pd.DataFrame(sens_rows).to_csv(f"{TABLE_DIR}/cost_sensitivity.csv", index=False)
    print("\n======== SENSITIVITY: money saved vs no system, by assumed review cost ========")
    print(pd.DataFrame(sens_rows).to_string(index=False, float_format=lambda v: f"{v:,.1f}"))

    # ---------------- Graphs ----------------
    print("\nCreating graphs...")
    cplots.plot_reliability(tables, metrics, best_method)
    aware = cost_df[cost_df["strategy"] == "Cost-aware rule"].iloc[0]["total_cost"]
    default = cost_df[cost_df["strategy"] == "Default 0.5 on raw scores"].iloc[0]["total_cost"]
    cplots.plot_cost_curve(grid, sweep_costs, no_system, aware, default, best_t, best_cost)
    cplots.plot_strategy_costs(rows)
    cplots.plot_sensitivity(SENSITIVITY_COSTS, savings, c)

    # ---------------- Save for later modules ----------------
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump({"method": best_method, "object": final_obj}, f"{MODEL_DIR}/calibrator.joblib")
    out = {"calibration_method": best_method, "review_cost": c,
           "decision_rule": "flag when calibrated_probability * amount > review_cost",
           "brier_by_method": {m: metrics[m]["brier"] for m in METHODS},
           "created": datetime.now().isoformat(timespec="seconds")}
    with open(f"{MODEL_DIR}/calibration_info.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {MODEL_DIR}/calibrator.joblib and {MODEL_DIR}/calibration_info.json")
    print("Module 4 complete.")


if __name__ == "__main__":
    main()
