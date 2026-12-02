"""
Module 3 graphs: professional SHAP plots.
Everything is drawn with matplotlib using the shared project style,
so these graphs match the Module 2 graphs.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from src.utils.plot_style import NAVY, apply_style, save_fig

RED = "#C44E52"    # pushes towards FRAUD
BLUE = "#4C72B0"   # pushes towards LEGITIMATE


def plot_global_importance(importance, n_rows, n_fraud, top_n=15):
    """Bar chart: average size of each feature's push on the fraud score."""
    apply_style()
    top = importance.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(top) + 2.2))
    ax.barh(top["feature"], top["mean_abs_shap"], color=NAVY, height=0.7)
    biggest = top["mean_abs_shap"].max()
    for y, v in enumerate(top["mean_abs_shap"]):
        ax.text(v + biggest * 0.01, y, f"{v:.4f}", va="center",
                fontsize=9, fontweight="bold", color=NAVY)
    share = importance.head(3)["share_pct"].sum()
    ax.set_xlim(0, biggest * 1.15)
    ax.set_xlabel("Mean |SHAP value|  (average push on the fraud score)")
    ax.set_title("Global Feature Importance (SHAP)")
    ax.grid(axis="y", visible=False)
    fig.text(0.01, -0.02,
             f"Top 3 features = {share:.0f}% of total importance. "
             f"Based on {n_rows} validation transactions ({n_fraud} fraud).",
             fontsize=8, color="#666666")
    return save_fig(fig, "07_shap_global_importance.png")


def plot_beeswarm(shap_vals, X, ranked_features, top_n=15, seed=42):
    """SHAP summary plot: every dot is one transaction, coloured by feature value."""
    apply_style()
    rng = np.random.default_rng(seed)
    top = list(ranked_features[:top_n])
    cols = list(X.columns)
    fig, ax = plt.subplots(figsize=(9.5, 0.45 * len(top) + 2.4))
    for rank, feat in enumerate(top):
        j = cols.index(feat)
        vals = X[feat].to_numpy(dtype=float)
        lo, hi = np.percentile(vals, [5, 95])
        shade = np.clip((vals - lo) / (hi - lo + 1e-12), 0, 1)
        y = (len(top) - 1 - rank) + rng.uniform(-0.3, 0.3, size=len(vals))
        ax.scatter(shap_vals[:, j], y, c=shade, cmap="coolwarm", vmin=0, vmax=1,
                   s=12, alpha=0.8, linewidths=0)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top[::-1])
    ax.axvline(0, color="#888888", lw=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("SHAP value  (left = pushes towards legitimate, right = pushes towards fraud)")
    ax.set_title("SHAP Summary: How Each Feature Pushes the Fraud Score")
    sm = ScalarMappable(norm=Normalize(0, 1), cmap="coolwarm")
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02, fraction=0.04, ticks=[0, 1])
    cbar.ax.set_yticklabels(["Low", "High"])
    cbar.set_label("Feature value")
    cbar.outline.set_visible(False)
    return save_fig(fig, "08_shap_beeswarm.png")


def plot_local_cases(cases, shap_vals, X, base_value, top_k=8):
    """Four single-transaction explanations (2 x 2 grid of bar charts)."""
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.4))
    for ax, case in zip(axes.ravel(), cases):
        i = case["pos"]
        sv = shap_vals[i]
        order = np.argsort(np.abs(sv))[::-1][:top_k][::-1]  # biggest ends up on top
        labels = [f"{X.columns[k]} = {X.iloc[i, k]:.2f}" for k in order]
        colors = [RED if v > 0 else BLUE for v in sv[order]]
        ax.barh(labels, sv[order], color=colors, height=0.65)
        ax.axvline(0, color="#888888", lw=1)
        ax.grid(axis="y", visible=False)
        actual = "Fraud" if case["y"] == 1 else "Legitimate"
        ax.set_title(f"{case['title']}\nModel fraud score {case['score']:.2f}  |  actual: {actual}",
                     fontsize=10.5)
        ax.set_xlabel("SHAP value  (red = towards fraud, blue = towards legitimate)")
    fig.suptitle("Why Did the Model Decide This? Single-Transaction Explanations",
                 fontsize=14, fontweight="bold")
    fig.text(0.01, 0.005,
             f"Fraud score = base value ({base_value:.2f}) + sum of all feature contributions. "
             "Only the 8 largest contributions are shown.", fontsize=8.5, color="#666666")
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    return save_fig(fig, "09_shap_local_explanations.png")


def plot_dependence(top_features, shap_vals, X, y):
    """For the top 3 features: feature value (x) against its SHAP push (y)."""
    apply_style()
    cols = list(X.columns)
    legit = (np.asarray(y) == 0)
    fig, axes = plt.subplots(1, len(top_features), figsize=(5 * len(top_features), 4.6))
    axes = np.atleast_1d(axes)
    for k, (ax, feat) in enumerate(zip(axes, top_features)):
        j = cols.index(feat)
        xv = X[feat].to_numpy(dtype=float)
        ax.scatter(xv[legit], shap_vals[legit, j], s=10, color="#9DB7D5", alpha=0.7,
                   linewidths=0, label="Legitimate")
        ax.scatter(xv[~legit], shap_vals[~legit, j], s=24, color=RED, alpha=0.9,
                   linewidths=0, label="Fraud")
        ax.axhline(0, color="#888888", lw=1)
        ax.set_xlabel(f"{feat} value")
        ax.set_ylabel("SHAP value" if k == 0 else "")
        ax.set_title(feat)
        if k == 0:
            ax.legend(loc="best")
    fig.suptitle("How the Top 3 Features Change the Fraud Score", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return save_fig(fig, "10_shap_dependence_top3.png")
