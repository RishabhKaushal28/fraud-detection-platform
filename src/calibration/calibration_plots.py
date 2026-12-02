"""
Module 4 graphs: calibration quality and cost analysis.
Drawn with the shared project style so they match the earlier graphs.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from src.utils.plot_style import NAVY, apply_style, save_fig

METHOD_COLORS = {"none": "#C44E52", "platt": "#4C72B0", "isotonic": "#55A868"}
METHOD_LABELS = {"none": "Raw model score", "platt": "Platt scaling", "isotonic": "Isotonic regression"}
UNIT = "currency units"


def plot_reliability(tables, metrics, best_method):
    """Left: reliability diagram. Right: Brier score (lower = better)."""
    apply_style()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.25, 1]})
    ax.plot([0, 1], [0, 1], color="#888888", linestyle="--", lw=1, label="Perfect calibration")
    for m, rows in tables.items():
        x = [r["mean_pred"] for r in rows]
        y = [r["obs_rate"] for r in rows]
        sizes = [25 + 7 * np.sqrt(r["count"]) for r in rows]
        ax.plot(x, y, color=METHOD_COLORS[m], lw=1.5, alpha=0.8)
        ax.scatter(x, y, s=np.minimum(sizes, 450), color=METHOD_COLORS[m], alpha=0.75,
                   edgecolor="white", linewidth=0.8, zorder=3)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Average predicted fraud probability (per bin)")
    ax.set_ylabel("Actual fraction of fraud (per bin)")
    ax.set_title("Reliability Diagram (out-of-fold)")
    handles = [Line2D([0], [0], color="#888888", linestyle="--", lw=1, label="Perfect calibration")]
    handles += [Line2D([0], [0], marker="o", linestyle="-", color=METHOD_COLORS[m], markersize=8,
                       label=METHOD_LABELS[m]) for m in tables]
    ax.legend(handles=handles, loc="upper left")

    names = list(metrics.keys())
    vals = [metrics[m]["brier"] for m in names]
    bars = ax2.bar([METHOD_LABELS[m] for m in names], vals,
                   color=[METHOD_COLORS[m] for m in names], width=0.6)
    for b, v, m in zip(bars, vals, names):
        label = f"{v:.5f}" + ("  (chosen)" if m == best_method else "")
        ax2.text(b.get_x() + b.get_width() / 2, v, label, ha="center", va="bottom",
                 fontsize=9, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, max(vals) * 1.25)
    ax2.set_ylabel("Brier score (lower is better)")
    ax2.set_title("Calibration Error by Method")
    ax2.grid(axis="x", visible=False)
    fig.text(0.01, -0.01, "Dot size = number of transactions in the bin. Probabilities are scored on "
             "held-out folds, so no method is judged on data it was fitted on.", fontsize=8, color="#666666")
    fig.tight_layout()
    return save_fig(fig, "11_calibration_reliability.png")


def plot_cost_curve(thresholds, costs, no_system, aware_cost, default_cost, best_t, best_cost):
    """Total cost against a single fixed threshold, with the other strategies as reference lines."""
    apply_style()
    fig, ax = plt.subplots(figsize=(10, 5.8))
    ax.plot(thresholds, costs, color=NAVY, lw=2.2, label="One fixed threshold on calibrated probability")
    ax.axhline(no_system, color="#888888", linestyle="--", lw=1.3, label=f"No system: {no_system:,.0f}")
    ax.axhline(default_cost, color="#C44E52", linestyle=":", lw=1.8,
               label=f"Default 0.5 on raw scores: {default_cost:,.0f}")
    ax.axhline(aware_cost, color="#55A868", lw=2, label=f"Cost-aware rule: {aware_cost:,.0f}")
    ax.scatter([best_t], [best_cost], s=90, color="#DD8452", zorder=5, edgecolor="white",
               label=f"Best fixed threshold ({best_t:.3f}): {best_cost:,.0f}")
    ax.set_xscale("log")
    ax.set_xlim(max(min(thresholds[thresholds > 0]), 1e-3), 1.0)
    ax.set_ylim(0, no_system * 1.6)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("Decision threshold (log scale)  -  the curve rises off the top for very low thresholds "
                  "(flagging almost everything)", fontsize=9.5)
    ax.set_ylabel(f"Total cost ({UNIT}) - lower is better")
    ax.set_title("Cost of Different Decision Rules on the Validation Split")
    ax.legend(loc="best")
    return save_fig(fig, "12_cost_vs_threshold.png")


def plot_strategy_costs(rows):
    """Stacked bars: money lost to missed fraud + money spent on reviews."""
    apply_style()
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    names = [r["strategy"] for r in rows]
    missed = np.array([r["missed_loss"] for r in rows])
    review = np.array([r["review_cost_total"] for r in rows])
    ax.barh(names, missed, color="#C44E52", label="Loss from missed fraud", height=0.6)
    ax.barh(names, review, left=missed, color="#4C72B0", label="Cost of reviewing alerts", height=0.6)
    for i, (m, r) in enumerate(zip(missed, review)):
        ax.text(m + r + max(missed + review) * 0.01, i, f"{m + r:,.0f}", va="center",
                fontsize=10, fontweight="bold", color=NAVY)
    ax.invert_yaxis()
    ax.set_xlim(0, max(missed + review) * 1.15)
    ax.set_xlabel(f"Total cost ({UNIT})")
    ax.set_title("What Each Decision Strategy Costs")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return save_fig(fig, "13_cost_strategy_comparison.png")


def plot_sensitivity(review_costs, savings, chosen_cost):
    """How much money each strategy saves as the assumed review cost changes."""
    apply_style()
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    colors = {"Default 0.5 on raw scores": "#C44E52", "Cost-aware rule": "#55A868",
              "Best fixed threshold (tuned)": "#DD8452"}
    for name, vals in savings.items():
        ax.plot(review_costs, vals, marker="o", lw=2, color=colors.get(name, NAVY), label=name)
    ax.axvline(chosen_cost, color="#888888", linestyle="--", lw=1)
    ax.text(chosen_cost, ax.get_ylim()[0], " assumed value", fontsize=8, color="#666666", va="bottom")
    ax.set_xscale("log")
    ax.set_xticks(review_costs)
    ax.set_xticklabels([f"{c:g}" for c in review_costs])
    ax.set_xlabel(f"Assumed cost of reviewing one alert ({UNIT}, log scale)")
    ax.set_ylabel(f"Money saved compared with no system ({UNIT})")
    ax.set_title("Sensitivity: Does the Conclusion Depend on the Assumed Review Cost?")
    ax.legend(loc="best")
    return save_fig(fig, "14_savings_sensitivity.png")
