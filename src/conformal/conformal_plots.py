"""
Plotting functions for Module 5: Conformal Prediction.
Follows the style from src/utils/plot_style.py.
Figures start from 15.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.plot_style import NAVY, apply_style, save_fig


def plot_coverage_by_class(repeats_df: pd.DataFrame, alpha_legit: float, alpha_fraud: float):
    """Figure 15: Empirical coverage distributions across repeated splits."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)

    target_legit = 1.0 - alpha_legit
    target_fraud = 1.0 - alpha_fraud

    # Legit class
    ax0 = axes[0]
    ax0.hist(repeats_df["cov_legit"] * 100, bins=20, color="#55A868", edgecolor="white", alpha=0.85)
    ax0.axvline(target_legit * 100, color=NAVY, linestyle="--", linewidth=2,
                label=f"Nominal Target: {target_legit*100:.1f}%")
    mean_legit = repeats_df["cov_legit"].mean() * 100
    ax0.axvline(mean_legit, color="#885CF6", linestyle="-", linewidth=2,
                label=f"Empirical Mean: {mean_legit:.2f}%")
    ax0.set_title(f"Legitimate Class Coverage\n(alpha_legit = {alpha_legit})")
    ax0.set_xlabel("Empirical Coverage (%)")
    ax0.set_ylabel("Repeat Count")
    ax0.legend(loc="upper left", fontsize=9)

    # Fraud class
    ax1 = axes[1]
    ax1.hist(repeats_df["cov_fraud"] * 100, bins=20, color="#C44E52", edgecolor="white", alpha=0.85)
    ax1.axvline(target_fraud * 100, color=NAVY, linestyle="--", linewidth=2,
                label=f"Nominal Target: {target_fraud*100:.1f}%")
    mean_fraud = repeats_df["cov_fraud"].mean() * 100
    ax1.axvline(mean_fraud, color="#885CF6", linestyle="-", linewidth=2,
                label=f"Empirical Mean: {mean_fraud:.2f}%")
    ax1.set_title(f"Fraud Class Coverage\n(alpha_fraud = {alpha_fraud})")
    ax1.set_xlabel("Empirical Coverage (%)")
    ax1.legend(loc="upper left", fontsize=9)

    fig.suptitle("Empirical Coverage across 200 Repeated Validation Splits", y=1.02, fontsize=13, fontweight="bold")
    save_fig(fig, "15_conformal_coverage_by_class.png")
    plt.close(fig)


def plot_set_distribution(status_counts: dict):
    """Figure 16: Distribution of Conformal Prediction Set Types."""
    apply_style()
    fig, ax = plt.subplots(figsize=(8, 4.8))

    labels = ["Confident Legit\n{legit}", "Confident Fraud\n{fraud}", "Uncertain\n{legit, fraud}", "Unusual\n{}"]
    keys = ["confident_legit", "confident_fraud", "uncertain", "unusual"]
    counts = [status_counts.get(k, 0) for k in keys]
    total = sum(counts)
    pcts = [c / total * 100 if total > 0 else 0 for c in counts]
    colors = ["#55A868", "#C44E52", "#885CF6", "#CCB974"]

    bars = ax.bar(labels, counts, color=colors, edgecolor="black", linewidth=0.8, alpha=0.9)
    for bar, pct, c in zip(bars, pcts, counts):
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, yval + (total * 0.015),
                f"{c:,}\n({pct:.2f}%)", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("Number of Transactions")
    ax.set_title("Distribution of Conformal Prediction Sets (Validation Split)")
    ax.set_ylim(0, max(counts) * 1.18)
    save_fig(fig, "16_conformal_set_distribution.png")
    plt.close(fig)


def plot_alpha_tradeoff(tradeoff_df: pd.DataFrame, default_alpha: float):
    """Figure 17: Sweep over alpha_legit showing human review burden vs coverage."""
    apply_style()
    fig, ax1 = plt.subplots(figsize=(8.5, 5))

    color_cov = "#55A868"
    color_rev = "#885CF6"

    ax1.set_xlabel("Significance Level alpha_legit (Tolerated Legit Error Rate)")
    ax1.set_ylabel("Legit Class Coverage (%)", color=color_cov, fontweight="bold")
    l1 = ax1.plot(tradeoff_df["alpha_legit"], tradeoff_df["cov_legit"] * 100, color=color_cov,
                  marker="o", linewidth=2, label="Legit Coverage (%)")
    ax1.tick_params(axis="y", labelcolor=color_cov)

    ax2 = ax1.twinx()
    ax2.set_ylabel("Review Rate / Human Workload (%)", color=color_rev, fontweight="bold")
    l2 = ax2.plot(tradeoff_df["alpha_legit"], tradeoff_df["review_rate"] * 100, color=color_rev,
                  marker="s", linewidth=2, linestyle="-.", label="Review Rate (%)")
    ax2.tick_params(axis="y", labelcolor=color_rev)

    ax1.axvline(default_alpha, color=NAVY, linestyle=":", linewidth=1.8,
                label=f"Selected alpha_legit = {default_alpha}")

    lines = l1 + l2 + [ax1.get_legend_handles_labels()[0][-1]]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="center right", fontsize=9)

    plt.title("Trade-Off: Conformal Coverage vs. Human Review Workload")
    save_fig(fig, "17_conformal_alpha_tradeoff.png")
    plt.close(fig)
