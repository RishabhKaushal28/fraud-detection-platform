"""
Shared plotting style for the whole project.
Every module imports from here, so all graphs look consistent and professional.
"""

import os

import matplotlib

matplotlib.use("Agg")  # save figures to files (no pop-up window needed)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# One colour per model family, so a reader can spot "boosting vs linear" at a glance.
FAMILY_COLORS = {
    "Linear": "#4C72B0",
    "Probabilistic": "#8172B3",
    "Instance-based": "#937860",
    "Single tree": "#CCB974",
    "Bagging ensemble": "#55A868",
    "Boosting": "#C44E52",
    "Neural network": "#DD8452",
}
NAVY = "#1B365D"
GRID = "#E5E7EB"


def apply_style() -> None:
    """Apply a clean, report-ready look to every matplotlib figure."""
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#444444",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "figure.facecolor": "white",
    })


def family_legend_handles(families):
    """Legend entries (coloured squares) for the model families present."""
    return [
        Line2D([0], [0], marker="s", linestyle="", markersize=9,
               markerfacecolor=FAMILY_COLORS[f], markeredgecolor="none", label=f)
        for f in FAMILY_COLORS if f in set(families)
    ]


def save_fig(fig, filename: str, out_dir: str = "reports/figures") -> str:
    """Save a figure as a high-resolution PNG and close it."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved figure -> {path}")
    return path
