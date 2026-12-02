"""
Professional comparison graphs for Module 2.
All functions take the results table (one row per model) and save a PNG
into reports/figures/.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve

from src.utils.plot_style import (
    FAMILY_COLORS, NAVY, apply_style, family_legend_handles, save_fig,
)

HEATMAP_COLUMNS = [
    ("pr_auc", "PR-AUC"),
    ("roc_auc", "ROC-AUC"),
    ("recall", "Recall"),
    ("precision", "Precision"),
    ("f1", "F1 (@0.5)"),
    ("best_f1", "Best F1"),
    ("mcc", "MCC"),
    ("balanced_acc", "Balanced Acc."),
]
TOP_COLORS = ["#1B365D", "#C44E52", "#55A868", "#DD8452", "#8172B3", "#937860"]


def plot_leaderboard(results, prevalence, n_val_rows, n_val_fraud):
    """Horizontal bar chart of PR-AUC with 95% bootstrap error bars."""
    apply_style()
    df = results.sort_values("pr_auc", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(df) + 2.2))

    colors = [FAMILY_COLORS[f] for f in df["family"]]
    err_lo = np.clip(df["pr_auc"] - df["pr_auc_lo"], 0, None)
    err_hi = np.clip(df["pr_auc_hi"] - df["pr_auc"], 0, None)
    ax.barh(df["model"], df["pr_auc"], color=colors, height=0.68,
            xerr=[err_lo, err_hi], error_kw={"ecolor": "#333333", "capsize": 3, "lw": 1})

    for i, row in df.iterrows():
        ax.text(min(row["pr_auc_hi"], 1.0) + 0.012, i, f"{row['pr_auc']:.3f}",
                va="center", fontsize=9, fontweight="bold", color=NAVY)

    ax.axvline(prevalence, color="#888888", linestyle="--", lw=1)
    ax.text(prevalence + 0.005, -0.9, f"no-skill = {prevalence:.4f}",
            fontsize=8, color="#666666", va="center")
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("PR-AUC (Average Precision) - higher is better")
    ax.set_title("Model Leaderboard: Precision-Recall AUC")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=family_legend_handles(df["family"]), loc="center left",
              bbox_to_anchor=(1.01, 0.5), title="Model family")
    fig.text(0.01, -0.01,
             f"Evaluated on the validation split: {n_val_rows:,} transactions, {n_val_fraud} fraud. "
             "Error bars = 95% bootstrap interval.", fontsize=8, color="#666666")
    return save_fig(fig, "01_pr_auc_leaderboard.png")


def plot_metrics_heatmap(results):
    """Models x metrics heatmap (colour = column-wise rank, text = real value)."""
    apply_style()
    df = results.sort_values("pr_auc", ascending=False).reset_index(drop=True)
    cols = [c for c, _ in HEATMAP_COLUMNS]
    labels = [l for _, l in HEATMAP_COLUMNS]
    values = df[cols].to_numpy(dtype=float)
    span = values.max(axis=0) - values.min(axis=0)
    span[span == 0] = 1.0
    norm = (values - values.min(axis=0)) / span

    fig, ax = plt.subplots(figsize=(10.5, 0.46 * len(df) + 2.4))
    ax.imshow(norm, cmap="Blues", aspect="auto", vmin=0, vmax=1.15)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df["model"])
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", labeltop=True, labelbottom=False, rotation=30)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("left")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:.3f}", ha="center", va="center", fontsize=8.5,
                    color="white" if norm[i, j] > 0.6 else "#1F2937")
    ax.set_title("Performance Heatmap (darker = better within each metric)", pad=34)
    return save_fig(fig, "02_metrics_heatmap.png")


def plot_pr_curves(top_names, y_true, score_dict, prevalence):
    """Precision-Recall curves of the top models."""
    apply_style()
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for name, color in zip(top_names, TOP_COLORS):
        p, r, _ = precision_recall_curve(y_true, score_dict[name])
        ap = results_ap(y_true, score_dict[name])
        ax.plot(r, p, color=color, lw=2, label=f"{name} (AP = {ap:.3f})")
    ax.axhline(prevalence, color="#888888", linestyle="--", lw=1, label=f"No-skill ({prevalence:.4f})")
    ax.set_xlabel("Recall (share of fraud caught)")
    ax.set_ylabel("Precision (share of alerts that are real fraud)")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.03)
    ax.set_title(f"Precision-Recall Curves - Top {len(top_names)} Models")
    ax.legend(loc="lower left")
    return save_fig(fig, "03_pr_curves_top_models.png")


def plot_roc_curves(top_names, y_true, score_dict):
    """ROC curves of the top models."""
    apply_style()
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for name, color in zip(top_names, TOP_COLORS):
        fpr, tpr, _ = roc_curve(y_true, score_dict[name])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="#888888", linestyle="--", lw=1, label="Random guess")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.03)
    ax.set_title(f"ROC Curves - Top {len(top_names)} Models")
    ax.legend(loc="lower right")
    return save_fig(fig, "04_roc_curves_top_models.png")


def plot_confusion_matrices(top_names, y_true, pred_dict):
    """Confusion matrices (default 0.5 decision rule) for the top models."""
    apply_style()
    n = len(top_names)
    ncols = 2 if n > 1 else 1
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.6 * ncols, 4.6 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, name in zip(axes, top_names):
        cm = confusion_matrix(y_true, pred_dict[name], labels=[0, 1])
        row_pct = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=1.2)
        ax.grid(False)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n({row_pct[i, j]:.1%})", ha="center", va="center",
                        fontsize=11, fontweight="bold",
                        color="white" if row_pct[i, j] > 0.55 else "#1F2937")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Predicted\nLegit", "Predicted\nFraud"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Actual\nLegit", "Actual\nFraud"])
        ax.set_title(name, fontsize=11)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("Confusion Matrices at the default 0.5 threshold (percent = share of each actual class)",
                 fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    return save_fig(fig, "05_confusion_matrices_top_models.png")


def plot_speed_vs_accuracy(results):
    """Scatter: training time (log scale) vs PR-AUC."""
    apply_style()
    fig, ax = plt.subplots(figsize=(10, 6.2))
    offsets = [(7, 7, "left"), (7, -14, "left"), (-7, 7, "right"), (-7, -14, "right")]
    ordered = results.sort_values("train_time_s").reset_index(drop=True)
    for k, row in ordered.iterrows():
        ax.scatter(row["train_time_s"], row["pr_auc"], s=110,
                   color=FAMILY_COLORS[row["family"]], edgecolor="white", linewidth=1, zorder=3)
        dx, dy, ha = offsets[k % len(offsets)]
        ax.annotate(row["model"], (row["train_time_s"], row["pr_auc"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=8, ha=ha)
    ax.set_xscale("log")
    lo, hi = ordered["train_time_s"].min(), ordered["train_time_s"].max()
    ax.set_xlim(lo / 3, hi * 4)
    ax.set_ylim(0, min(1.05, results["pr_auc"].max() + 0.12))
    ax.set_xlabel("Training time in seconds (log scale) - lower is faster")
    ax.set_ylabel("PR-AUC - higher is better")
    ax.set_title("Accuracy vs Training Cost")
    ax.legend(handles=family_legend_handles(results["family"]), loc="lower right", title="Model family")
    return save_fig(fig, "06_speed_vs_accuracy.png")


def results_ap(y_true, scores):
    from sklearn.metrics import average_precision_score
    return average_precision_score(y_true, scores)
